"""Bounded decision review context, shared with the independently deployed host."""
import json
from math import isfinite


SIGNALS = ("next_session", "above_ma5", "above_ma20", "below_ma20", "pullback_ma5")


def decode_object(text):
    """Read a complete JSON object, including nested review plans."""
    if not isinstance(text, str):
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def build_context(date, quotes, positions, cash, equity, allowed_buys, previous=None):
    held = {p["code"]: p for p in positions}
    allowed = set(quotes) if allowed_buys is None else set(allowed_buys)
    opportunities = []
    portfolio = []
    for code, quote in quotes.items():
        price, ma5, ma20 = (quote.get(key) for key in ("price", "ma5", "ma20"))
        if price is None or not isfinite(price) or price <= 0:
            continue
        item = {"code": code, **quote}
        if code in held:
            cost = held[code].get("cost", 0)
            item["pnl_pct"] = round((price / cost - 1) * 100, 2) if cost > 0 else None
            item["below_ma20"] = price < ma20 if ma20 else None
            portfolio.append(item)
        elif code in allowed:
            item["trend"] = bool(ma5 and ma20 and ma5 > ma20)
            opportunities.append(item)
    opportunities.sort(key=lambda q: (
        not q["trend"], abs(q["price"] / q["ma5"] - 1) if q["ma5"] else 1, q["code"]))
    previous = previous if previous and previous.get("date", date) < date else None
    check = None
    if previous and isinstance(previous.get("plan"), dict):
        plan = previous["plan"]
        quote = quotes.get(plan.get("code"), {})
        price = quote.get("price")
        signal = plan.get("signal")
        ma5, ma20 = quote.get("ma5"), quote.get("ma20")
        met = None
        if signal == "next_session":
            met = True
        elif price and signal == "above_ma5" and ma5:
            met = price >= ma5
        elif price and signal == "above_ma20" and ma20:
            met = price >= ma20
        elif price and signal == "below_ma20" and ma20:
            met = price < ma20
        elif price and signal == "pullback_ma5" and ma5 and ma20:
            met = ma5 > ma20 and abs(price / ma5 - 1) <= .01
        check = {"from_date": previous["date"], "plan": plan, "due": True, "condition_met": met}
    return {"date": date, "cash_ratio": round(cash / equity, 4) if equity > 0 else 0,
            "portfolio": portfolio, "opportunities": opportunities[:3],
            "eligible_new_count": len(opportunities), "previous_check": check,
            "hold_streak": int((previous or {}).get("hold_streak", 0)),
            "instruments": {code: q["name"] for code, q in quotes.items()}}


def instructions(context):
    facts = {key: value for key, value in context.items() if key != "instruments"}
    return (
        "\n先分别复核现有持仓和新机会，再决定行动。不要只因已有持仓就略过其他机会。"
        "下列机会是待评估候选，不是买入指令；纪律允许时可考虑小仓试验，也可以有依据地观望。"
        "上次计划已到复查时间时，核对 condition_met，并在 reason 中说明维持或改变判断的依据。"
        "条件满足也不强制下单，继续等待需交代新的理由。"
        "名称与六位代码必须一致。额外返回 name 和 review_plan。"
        'review_plan 格式为 {"code":"自选代码或空串","signal":"next_session|above_ma5|above_ma20|below_ma20|pullback_ma5","note":"下次复查什么"}。'
        "next_session 表示下一次决策复查；其余信号分别为站上MA5、站上MA20、跌破MA20、"
        "趋势向上且距离MA5不超过1%。信号按下次可用日线重算，不能当作已实现盈亏。"
        "\n决策复核事实\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":")))


def finish_review(proposal, context):
    """Attach server-derived context and keep ambiguous identity from placing orders."""
    proposal = dict(proposal)
    code = proposal.get("code", "")
    names = context["instruments"]
    supplied_name = proposal.pop("name", "")
    reason = proposal.get("reason", "")
    other_names = [name for other, name in names.items() if other != code and name in reason]
    mismatch = code in names and (
        (supplied_name and supplied_name != names[code])
        or (other_names and names[code] not in reason))
    if mismatch:
        proposal.update(action="hold", code="", weight=0,
                        reason=("标的名称与代码需复核。" + reason)[:200])
    plan = proposal.pop("review_plan", None)
    valid = (isinstance(plan, dict) and plan.get("signal") in SIGNALS
             and isinstance(plan.get("code", ""), str)
             and (plan.get("code", "") in names or
                  (not plan.get("code") and plan["signal"] == "next_session")))
    if valid:
        plan = {"code": plan.get("code", ""), "signal": plan["signal"],
                "note": str(plan.get("note", ""))[:100]}
    else:
        candidates = context["opportunities"] or context["portfolio"]
        plan = {"code": candidates[0]["code"] if candidates else "",
                "signal": "next_session", "note": "下次重新比较持仓与新机会"}
    proposal["_decision_review"] = {
        "date": context["date"], "context": context, "plan": plan,
        "plan_source": "agent" if valid else "next_session_default",
        "identity_mismatch": bool(mismatch),
        "hold_streak": context["hold_streak"] + 1 if proposal["action"] == "hold" else 0}
    return proposal
