import numpy as np
import pandas as pd

FEATURES = ["login_hour", "session_minutes", "tx_count", "avg_amount", "failed_logins", "new_device", "api_rate"]

NORMAL_PATTERNS = {
    "morning_balance_check": (8, 3, 0, 0, 0, 0.05, 4),
    "salary_day_transfer": (12, 6, 2, 1500, 0, 0.05, 6),
    "bill_payment": (19, 5, 3, 120, 0, 0.05, 5),
    "card_statement_review": (21, 8, 0, 0, 0, 0.05, 7),
    "family_remittance": (18, 4, 1, 400, 0, 0.1, 5),
    "savings_deposit": (10, 4, 1, 800, 0, 0.05, 4),
    "loan_inquiry": (14, 12, 0, 0, 0, 0.1, 9),
    "mobile_topup": (16, 2, 1, 25, 0, 0.05, 3),
    "fund_portfolio_view": (11, 10, 0, 0, 0, 0.05, 8),
    "weekend_shopping": (15, 7, 4, 60, 0, 0.1, 6),
}

ANOMALY_PATTERNS = {
    "credential_stuffing": (3, 1, 0, 0, 8, 0.95, 40),
    "account_takeover_drain": (2, 4, 5, 9000, 3, 0.95, 15),
    "bot_scraping": (4, 30, 0, 0, 3, 0.9, 120),
    "money_mule_burst": (1, 9, 25, 700, 3, 0.9, 30),
    "sim_swap_wire": (23, 3, 1, 25000, 3, 1.0, 12),
}

NEW_NORMAL_PATTERNS = {
    "crypto_spot_trading": (22, 25, 18, 350, 0, 0.05, 45),
    "crypto_price_watch": (1, 40, 0, 0, 0, 0.05, 60),
    "crypto_night_scalping": (3, 15, 30, 150, 0, 0.05, 50),
    "crypto_wallet_withdrawal": (0, 6, 1, 12000, 0, 0.05, 10),
    "crypto_portfolio_rebalance": (23, 12, 10, 2500, 0, 0.05, 35),
}

PHASE_MIX = {
    "initial": [(NORMAL_PATTERNS, "normal", 0.95), (ANOMALY_PATTERNS, "anomaly", 0.05)],
    "shift": [(NORMAL_PATTERNS, "normal", 0.70), (NEW_NORMAL_PATTERNS, "new_normal", 0.25), (ANOMALY_PATTERNS, "anomaly", 0.05)],
}


def sample_features(profile: tuple, rng: np.random.Generator) -> dict:
    """Draws one noisy session from a pattern profile ordered like FEATURES."""
    hour, minutes, tx, amount, failed, new_device, api = profile
    return {
        "login_hour": float(round(rng.normal(hour, 1.5)) % 24),
        "session_minutes": float(round(minutes * np.exp(rng.normal(0, 0.3)) + 0.5, 1)),
        "tx_count": float(rng.poisson(tx)),
        "avg_amount": float(round(amount * np.exp(rng.normal(0, 0.3)), 2)),
        "failed_logins": float(rng.poisson(failed)),
        "new_device": float(rng.binomial(1, new_device)),
        "api_rate": float(round(api * np.exp(rng.normal(0, 0.25)), 1)),
    }


def generate_sessions(n: int, phase: str = "initial", seed: int | None = None) -> pd.DataFrame:
    """Generates n labelled banking sessions; the 'shift' phase injects the new crypto trading patterns."""
    rng = np.random.default_rng(seed)
    rows = []
    for patterns, truth, share in PHASE_MIX[phase]:
        for name in rng.choice(list(patterns), size=round(n * share)):
            rows.append({"pattern": str(name), "ground_truth": truth, "phase": phase, **sample_features(patterns[name], rng)})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
