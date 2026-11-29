import os

def fallback(customer, probability):
    factors=[]
    if not customer["is_active_member"]: factors.append("Review the customer's recent activity and offer support to help them use relevant account features.")
    if customer["tenure"]<=2: factors.append("Offer onboarding guidance and check whether the customer understands the available services.")
    if customer["num_of_products"]==1: factors.append("Ask about unmet banking needs before suggesting any relevant additional service.")
    if not factors: factors.append("Contact the customer to understand their experience and offer help based on their stated needs.")
    return f"""### Risk summary
Estimated churn probability: **{probability:.1%}**.

This is a model estimate, not a certainty or a statement about the customer's intentions.

### Suggested human-reviewed actions
{chr(10).join('- '+x for x in factors)}

### Relationship manager checklist
1. Contact the customer through an approved channel.
2. Ask about their experience and needs.
3. Offer only relevant, policy-approved support.
4. Record the outcome and monitor engagement.

Do not use this prediction alone to make decisions about credit eligibility, pricing, or access to banking services."""

def retention_copilot(customer, probability):
    key=os.getenv("GROQ_API_KEY")
    if not key:
        return fallback(customer,probability),"local fallback (no GROQ_API_KEY configured)"
    try:
        from groq import Groq
        client=Groq(api_key=key)
        prompt=f"""You are a responsible bank customer retention assistant. The churn score is uncertain, not a fact. Give a concise explanation and 3 respectful, non-discriminatory retention actions for human review. Never recommend changing credit eligibility, pricing, or access to services. Customer: {customer}. Predicted churn probability: {probability:.1%}."""
        result=client.chat.completions.create(model="openai/gpt-oss-120b",
            messages=[{"role":"system","content":"Be concise, cautious and actionable."},{"role":"user","content":prompt}],temperature=.25)
        return result.choices[0].message.content,"Groq Llama 3.3"
    except Exception:
        return fallback(customer,probability),"local fallback (LLM unavailable)"



def test_groq_connection():
    """Make a minimal live request to verify the configured Groq API key."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return False, "GROQ_API_KEY is not configured. Add it to .env and restart the app."
    try:
        from groq import Groq
        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "Reply with exactly: API connection successful"}],
            temperature=0,
            max_tokens=20,
        )
        return True, response.choices[0].message.content
    except Exception as exc:
        return False, f"Groq API request failed: {type(exc).__name__}: {exc}"
