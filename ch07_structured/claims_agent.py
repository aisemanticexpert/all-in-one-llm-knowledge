# file: ch07_structured/claims_agent.py
"""Project 1: turn messy claim emails into validated, schema-checked JSON."""
import json
import logging
import re
from datetime import date, datetime, timezone
from typing import Literal, Optional

import openai
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from llm import client, MODEL

MAX_ATTEMPTS = 3  # bad outputs we tolerate before giving up
MAX_CALLS = 6     # hard cap on model calls (tool rounds + retries)

# ---------- Logging: one JSON object per line ----------
log = logging.getLogger("claims")
log.addHandler(logging.FileHandler("validation_failures.jsonl"))  # msg only


def log_failure(stage: str, attempt: int, error: str, raw: str) -> None:
    log.warning(json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage, "attempt": attempt,
        "error": error[:2000], "raw_output": raw[:2000]}))


def describe(e: ValidationError) -> str:  # short, model-friendly error list
    return "\n".join(f"- {'.'.join(map(str, err['loc'])) or 'claim'}: {err['msg']}"
                     for err in e.errors())


# ---------- The output schema, with business rules ----------
class ClaimItem(BaseModel):
    description: str
    amount: float = Field(description="Amount claimed for this item")


class InsuranceClaim(BaseModel):
    policy_number: str = Field(description="Format POL-123456")
    claimant_name: str
    claim_type: Literal["auto", "home", "travel"]
    incident_date: str = Field(description="ISO date, YYYY-MM-DD")
    items: list[ClaimItem]
    total_amount: float
    currency: Literal["USD", "EUR", "GBP", "INR"]
    contact_phone: Optional[str] = Field(description="null if not given")
    policy_verified: bool = Field(description="true only if the policy is active")

    @field_validator("policy_number")
    @classmethod
    def policy_format(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"POL-\d{6}", v):
            raise ValueError("policy_number must look like POL-123456")
        return v

    @field_validator("incident_date")
    @classmethod
    def date_not_in_future(cls, v: str) -> str:
        if date.fromisoformat(v) > date.today():  # also rejects non-ISO text
            raise ValueError("incident_date cannot be in the future")
        return v

    @model_validator(mode="after")
    def total_matches_items(self) -> "InsuranceClaim":
        if not self.items or any(i.amount <= 0 for i in self.items):
            raise ValueError("need at least one item, each with amount > 0")
        item_sum = round(sum(i.amount for i in self.items), 2)
        if abs(item_sum - self.total_amount) > 0.01:
            raise ValueError(f"total_amount {self.total_amount} does not "
                             f"equal the sum of items {item_sum}")
        return self


# ---------- A tool whose output we do NOT trust blindly ----------
class LookupPolicy(BaseModel):
    """Look up a policy in the policy administration system."""
    policy_number: str


class PolicyRecord(BaseModel):
    policy_number: str
    holder: str
    status: Literal["active", "lapsed"]
    coverage_limit: float = Field(gt=0)

    @field_validator("status", mode="before")
    @classmethod
    def normalise_status(cls, v: object) -> str:
        return str(v).strip().lower()


POLICY_DB = {  # stands in for a legacy system; one record is corrupt
    "POL-482913": {"policy_number": "POL-482913", "holder": "Priya Sharma",
                   "status": "ACTIVE", "coverage_limit": 5000},
    "POL-100200": {"policy_number": "POL-100200", "holder": None,
                   "status": "??", "coverage_limit": -1},
}


def lookup_policy(policy_number: str) -> str:
    raw = POLICY_DB.get(policy_number.strip().upper())
    if raw is None:
        return json.dumps({"error": f"No policy found for {policy_number}"})
    try:
        return PolicyRecord.model_validate(raw).model_dump_json()
    except ValidationError as e:
        log_failure("tool:lookup_policy", 0, describe(e), json.dumps(raw))
        return json.dumps({"error": "Policy system returned invalid data. "
                                    "Treat the policy as unverified."})


TOOLS = [openai.pydantic_function_tool(LookupPolicy, name="lookup_policy")]


def assistant_turn(msg) -> dict:  # plain dict: drops SDK-only fields like `parsed`
    return {"role": "assistant", "content": msg.content, "tool_calls": [
        {"id": tc.id, "type": "function",
         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
        for tc in msg.tool_calls]}


SYSTEM = ("Extract the insurance claim from the email. First call lookup_policy. "
          "Copy amounts exactly, never invent data, use null for unknown fields.")


def extract_claim(email: str) -> InsuranceClaim | None:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": email}]
    failures = 0
    for _ in range(MAX_CALLS):
        raw_text = ""
        try:
            raw = client.chat.completions.with_raw_response.parse(
                model=MODEL, messages=messages, tools=TOOLS,
                response_format=InsuranceClaim, max_completion_tokens=4000)
            body = json.loads(raw.text)  # the exact JSON the API sent back
            raw_text = body["choices"][0]["message"]["content"] or ""
            completion = raw.parse()  # schema check + our validators run here
        except ValidationError as e:
            error = describe(e)
        except openai.LengthFinishReasonError:
            error = "Your answer was cut off. Return only the JSON object."
        else:
            msg = completion.choices[0].message
            if msg.tool_calls:  # the model wants data before answering
                messages.append(assistant_turn(msg))
                for tc in msg.tool_calls:
                    args = LookupPolicy.model_validate_json(tc.function.arguments)
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": lookup_policy(args.policy_number)})
                continue
            if msg.refusal:  # the model declined; parsed will be None
                log_failure("refusal", failures + 1, msg.refusal, "")
            return msg.parsed
        failures += 1
        log_failure("extraction", failures, error, raw_text)
        if failures >= MAX_ATTEMPTS:
            return None
        messages.append({"role": "assistant", "content": raw_text or "(no output)"})
        messages.append({"role": "user", "content": "Your JSON failed validation:"
                         f"\n{error}\nFix these problems and return the whole JSON."})
    return None


if __name__ == "__main__":
    email = """hi my car got rear-ended on 3rd of march 2026. policy no pol-482913
    (Priya Sharma). garage quote: bumper 1,150 usd, tail light 230, towing $95.
    total should be 1475. call me 555-0142"""
    claim = extract_claim(email)
    print(claim.model_dump_json(indent=2) if claim else "Extraction failed")
