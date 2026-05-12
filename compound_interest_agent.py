import anthropic
from anthropic import beta_tool

client = anthropic.Anthropic()

SYSTEM_PROMPT = (
    "You are a financial calculator assistant. "
    "Use the calculate_compound_interest tool to compute compound interest results, "
    "then explain the results clearly."
)


@beta_tool
def calculate_compound_interest(
    principal: float, rate: float, time: float, n: float = 1
) -> dict:
    """Calculate compound interest using the formula A = P(1 + r/n)^(nt).

    Args:
        principal: The initial principal amount in dollars.
        rate: Annual interest rate as a decimal (e.g., 0.05 for 5%).
        time: Time period in days.
        n: Number of times interest is compounded per year. Defaults to 1 (annually).
    """
    time_years = time / 365
    total = principal * (1 + rate / n) ** (n * time_years)
    interest_earned = total - principal
    return {
        "principal": round(principal, 2),
        "annual_rate_percent": round(rate * 100, 4),
        "time_days": time,
        "time_years": round(time_years, 6),
        "compounding_periods_per_year": n,
        "total": round(total, 2),
        "interest_earned": round(interest_earned, 2),
    }


def run_agent(principal: float, rate: float, time: float = 365, n: float = 1) -> str:
    """Run the compound interest calculator agent and return the final answer."""
    messages = [
        {
            "role": "user",
            "content": (
                f"Calculate compound interest for a principal of ${principal:,.2f}, "
                f"annual rate of {rate * 100}%, over {time} day(s), "
                f"compounded {int(n)} time(s) per year. What is the total amount?"
            ),
        }
    ]

    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        tools=[calculate_compound_interest],
        messages=messages,
    )

    final_text = "Unable to calculate compound interest."
    for message in runner:
        for block in message.content:
            if hasattr(block, "type") and block.type == "text":
                final_text = block.text

    return final_text


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        p = float(sys.argv[1])
        r = float(sys.argv[2])
        t = float(sys.argv[3]) if len(sys.argv) > 3 else 365.0
        periods = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    else:
        p, r, t, periods = 1000.0, 0.05, 3650.0, 1.0

    print(f"\nPrincipal: ${p:,.2f} | Rate: {r * 100}% | Time: {t} days | n={int(periods)}\n")
    print(run_agent(principal=p, rate=r, time=t, n=periods))
