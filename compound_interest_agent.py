import anthropic
import json


client = anthropic.Anthropic()

tools = [
    {
        "name": "calculate_compound_interest",
        "description": (
            "Calculate compound interest using the formula A = P(1 + r/n)^(nt). "
            "Returns the total amount and interest earned."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "principal": {
                    "type": "number",
                    "description": "The initial principal amount in dollars.",
                },
                "rate": {
                    "type": "number",
                    "description": "Annual interest rate as a decimal (e.g., 0.05 for 5%).",
                },
                "time": {
                    "type": "number",
                    "description": "Time period in days.",
                },
                "n": {
                    "type": "number",
                    "description": (
                        "Number of times interest is compounded per year. "
                        "Defaults to 1 (annually)."
                    ),
                },
            },
            "required": ["principal", "rate", "time"],
        },
    }
]


def calculate_compound_interest(
    principal: float, rate: float, time: float, n: float = 1
) -> dict:
    """A = P(1 + r/n)^(nt), where time is converted from days to years."""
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

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            tools=tools,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            for block in response.content:
                if block.type == "text":
                    return block.text
            break

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    inp = block.input
                    result = calculate_compound_interest(
                        principal=inp["principal"],
                        rate=inp["rate"],
                        time=inp["time"],
                        n=inp.get("n", 1),
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result),
                        }
                    )

            messages.append({"role": "user", "content": tool_results})
        else:
            break

    return "Unable to calculate compound interest."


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
