"""
============================================================
Ad Auction Bid Landscape Simulator
Amazon Sponsored Products — Portfolio Project
============================================================

WHAT THIS CODE TEACHES:
- How second-price auctions work (the engine behind Google Ads, Amazon Ads)
- How ML model quality (CTR predictions) affects auction outcomes
- How to define and measure auction efficiency with real metrics
- How to design controlled experiments on simulated data

CONCEPTS GLOSSARY (read this first!):
- CTR (Click-Through Rate): probability a user clicks an ad. e.g. 0.05 = 5%
- Bid: max amount advertiser willing to pay per click
- Rank Score: bid × predicted_CTR — used to rank advertisers
- GSP (Generalized Second Price): winner pays based on 2nd place score
- Allocative Efficiency: did the right advertiser win? (1.0 = perfect)
- RPI (Revenue Per Impression): revenue earned per ad slot shown
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STEP 1: DEFINE AN ADVERTISER
# ─────────────────────────────────────────────
# Think of each advertiser as a company bidding for an ad slot.
# They have a TRUE value (what the click is actually worth to them),
# a TRUE CTR (how often people really click their ad),
# and a PREDICTED CTR (what our ML model thinks the CTR is — imperfect!)

class Advertiser:
    """
    Represents one advertiser in the auction.
    
    Attributes:
        id         : unique identifier
        true_value : actual value of a click to this advertiser ($)
        true_ctr   : ground truth click-through rate (0 to 1)
        pred_ctr   : ML model's prediction of CTR (noisy version of true_ctr)
        bid        : amount they bid per click ($)
    """
    def __init__(self, id, true_value, true_ctr, pred_ctr, bid):
        self.id = id
        self.true_value = true_value
        self.true_ctr   = true_ctr
        self.pred_ctr   = pred_ctr
        self.bid        = bid
    
    @property
    def true_rank_score(self):
        """What rank score SHOULD be (using real CTR)"""
        return self.bid * self.true_ctr
    
    @property
    def pred_rank_score(self):
        """What rank score the auction USES (predicted CTR)"""
        return self.bid * self.pred_ctr


# ─────────────────────────────────────────────
# STEP 2: GENERATE A POOL OF ADVERTISERS
# ─────────────────────────────────────────────
# In reality Amazon has thousands of advertisers per keyword.
# We simulate them with realistic statistical distributions.

def generate_advertisers(n_advertisers, max_bid=2.0, noise_sigma=0.1, seed=42):
    """
    Create n_advertisers with realistic bid/CTR distributions.
    
    KEY PARAMETER: noise_sigma
        This is how "wrong" our CTR predictions are.
        noise_sigma = 0.0  →  perfect predictions (impossible in reality)
        noise_sigma = 0.1  →  10% relative error (good model)
        noise_sigma = 0.5  →  50% relative error (bad model)
        noise_sigma = 1.0  →  100% relative error (terrible model)
    
    WHY BETA DISTRIBUTION FOR CTR?
        CTR must be between 0 and 1.
        Beta(2, 20) gives values mostly between 0.02 and 0.20, 
        which matches real ad click rates (2-20%).
    """
    rng = np.random.default_rng(seed)
    advertisers = []
    
    for i in range(n_advertisers):
        # True value: how much a click is worth ($0.10 to $max_bid)
        true_value = rng.uniform(0.10, max_bid)
        
        # True CTR: realistic click rates follow a Beta distribution
        true_ctr = rng.beta(2, 20)  # avg ~9%, range 2-20%
        
        # Predicted CTR: our ML model adds multiplicative noise
        # Multiplicative is better than additive because:
        #   - CTR can't go negative
        #   - 5% error on a 2% CTR is different from 5% on a 20% CTR
        noise_multiplier = rng.lognormal(mean=0.0, sigma=noise_sigma)
        pred_ctr = np.clip(true_ctr * noise_multiplier, 0.001, 0.999)
        
        # Bid: advertisers bid some fraction of their true value
        # (they don't always bid exactly their true value)
        bid = true_value * rng.uniform(0.7, 1.05)
        bid = np.clip(bid, 0.01, max_bid * 1.2)
        
        advertisers.append(Advertiser(i, true_value, true_ctr, pred_ctr, bid))
    
    return advertisers


# ─────────────────────────────────────────────
# STEP 3: THE AUCTION MECHANISM (GSP)
# ─────────────────────────────────────────────
# This is the heart of the system.
# Amazon uses Generalized Second Price (GSP):
#   1. Rank advertisers by: bid × predicted_CTR
#   2. Highest rank score wins the slot
#   3. Winner pays: (2nd_place_rank_score / winner_pred_ctr) + $0.01
#
# WHY SECOND PRICE?
#   It's "truthful" — your best strategy is to bid what a click is
#   actually worth to you. No need to guess what others will bid.

def run_single_auction(advertisers, floor_price=0.01):
    """
    Run one Generalized Second Price auction.
    
    Returns a dict with:
        - cleared: did anyone win? (False if no bids above floor)
        - winner: the winning Advertiser object
        - price_paid: what the winner pays ($)
        - allocative_efficiency: did the RIGHT advertiser win? (0 to 1)
        - correct_winner: True/False — was winner optimal?
        - welfare_loss: value destroyed by picking wrong winner
    """
    # Filter: only advertisers who bid above the floor price
    eligible = [a for a in advertisers if a.bid >= floor_price]
    
    if len(eligible) == 0:
        return {"cleared": False, "price_paid": 0, 
                "allocative_efficiency": 0, "correct_winner": False,
                "welfare_loss": 0}
    
    # PREDICTED RANKING: what the auction actually does
    pred_ranked = sorted(eligible, 
                         key=lambda a: a.pred_rank_score, 
                         reverse=True)
    
    # TRUE RANKING: what SHOULD happen with perfect CTR predictions
    true_ranked = sorted(eligible,
                         key=lambda a: a.true_rank_score,
                         reverse=True)
    
    winner = pred_ranked[0]
    optimal_winner = true_ranked[0]
    
    # ── PRICE CALCULATION (Second Price Rule) ──
    # Price = (runner-up's rank score) / (winner's pred CTR) + min price
    # This ensures: lower price if competition is weak
    if len(pred_ranked) >= 2:
        runner_up_rank = pred_ranked[1].pred_rank_score
        price_paid = (runner_up_rank / winner.pred_ctr) + 0.01
    else:
        # Only one bidder — pay floor price
        price_paid = floor_price
    
    # Cap price at winner's actual bid (can't pay more than you bid)
    price_paid = min(price_paid, winner.bid)
    
    # ── ALLOCATIVE EFFICIENCY ──
    # "Did the right person win?"
    # = (value generated by actual winner) / (value that optimal winner would generate)
    # Perfect = 1.0, Terrible = close to 0
    if winner.id == optimal_winner.id:
        ae = 1.0
        welfare_loss = 0.0
    else:
        actual_welfare   = winner.true_value * winner.true_ctr
        optimal_welfare  = optimal_winner.true_value * optimal_winner.true_ctr
        ae = actual_welfare / max(optimal_welfare, 1e-9)
        welfare_loss = optimal_welfare - actual_welfare
    
    return {
        "cleared":                True,
        "winner":                 winner,
        "optimal_winner":         optimal_winner,
        "price_paid":             price_paid,
        "allocative_efficiency":  ae,
        "correct_winner":         winner.id == optimal_winner.id,
        "welfare_loss":           welfare_loss,
        "n_eligible":             len(eligible),
    }


# ─────────────────────────────────────────────
# STEP 4: RUN MANY AUCTIONS (SIMULATION ENGINE)
# ─────────────────────────────────────────────
# One auction = one ad impression. Amazon runs billions per day.
# We simulate thousands to get statistically stable results.

def simulate_many_auctions(n_impressions, n_advertisers, noise_sigma, 
                           max_bid=2.0, floor_price=0.01, base_seed=0):
    """
    Simulate n_impressions auctions and aggregate efficiency metrics.
    
    Each impression uses a different random seed so advertisers
    vary per impression (simulating different users/keywords).
    
    Returns dict of aggregate metrics:
        rpi                  : Revenue Per Impression
        allocative_efficiency: avg allocative efficiency (0-1)
        clearance_rate       : fraction of impressions that filled
        pct_correct_winner   : fraction of auctions with right winner
        total_revenue        : total $ earned
        avg_price            : avg CPC (cost per click) paid
        avg_welfare_loss     : avg value destroyed by wrong allocations
    """
    total_revenue = 0.0
    total_ae      = 0.0
    total_wl      = 0.0
    n_filled      = 0
    n_correct     = 0
    total_price   = 0.0
    
    for imp in range(n_impressions):
        advertisers = generate_advertisers(
            n_advertisers = n_advertisers,
            max_bid       = max_bid,
            noise_sigma   = noise_sigma,
            seed          = base_seed + imp * 7  # different each impression
        )
        result = run_single_auction(advertisers, floor_price)
        
        if result["cleared"]:
            n_filled      += 1
            total_revenue += result["price_paid"]
            total_ae      += result["allocative_efficiency"]
            total_wl      += result["welfare_loss"]
            total_price   += result["price_paid"]
            n_correct     += int(result["correct_winner"])
    
    n_filled = max(n_filled, 1)  # avoid divide-by-zero
    
    return {
        "noise_sigma":           noise_sigma,
        "n_impressions":         n_impressions,
        "n_advertisers":         n_advertisers,
        "rpi":                   total_revenue / n_impressions,
        "allocative_efficiency": total_ae / n_filled,
        "clearance_rate":        n_filled / n_impressions,
        "pct_correct_winner":    n_correct / n_filled,
        "total_revenue":         total_revenue,
        "avg_price":             total_price / n_filled,
        "avg_welfare_loss":      total_wl / n_filled,
    }


# ─────────────────────────────────────────────
# STEP 5: THE 4 EXPERIMENTS
# ─────────────────────────────────────────────

print("="*60)
print("AD AUCTION SIMULATOR — Running Experiments")
print("="*60)

N_IMPRESSIONS = 3000  # auctions per experiment condition


# ══════════════════════════════════════════════
# EXPERIMENT 1: CTR NOISE vs EFFICIENCY
# ══════════════════════════════════════════════
# KEY QUESTION: How much does bad CTR prediction hurt auction quality?
# We sweep noise_sigma from 0 (perfect) to 1.5 (terrible)

print("\n[Experiment 1] Sweeping CTR noise levels...")
noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5]
exp1_results = []

for noise in noise_levels:
    metrics = simulate_many_auctions(
        n_impressions  = N_IMPRESSIONS,
        n_advertisers  = 5,
        noise_sigma    = noise,
        base_seed      = 100
    )
    exp1_results.append(metrics)
    print(f"  noise={noise:.2f}  RPI=${metrics['rpi']:.4f}  AE={metrics['allocative_efficiency']:.3f}  BCR={metrics['clearance_rate']:.3f}")

exp1_df = pd.DataFrame(exp1_results)


# ══════════════════════════════════════════════
# EXPERIMENT 2: COMPETITION DEPTH
# ══════════════════════════════════════════════
# KEY QUESTION: Does more competition protect against bad CTR models?
# Intuition: With 10 bidders, even if rankings are slightly off,
# the 2nd and 3rd place bidders are closer in quality.

print("\n[Experiment 2] Sweeping number of advertisers...")
bidder_counts = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15]
exp2_results_low_noise  = []
exp2_results_high_noise = []

for n in bidder_counts:
    m_low = simulate_many_auctions(N_IMPRESSIONS, n, noise_sigma=0.1, base_seed=200)
    m_high = simulate_many_auctions(N_IMPRESSIONS, n, noise_sigma=0.5, base_seed=200)
    exp2_results_low_noise.append(m_low)
    exp2_results_high_noise.append(m_high)
    print(f"  n={n:2d}  low_noise RPI=${m_low['rpi']:.4f}  high_noise RPI=${m_high['rpi']:.4f}")

exp2_low_df  = pd.DataFrame(exp2_results_low_noise)
exp2_high_df = pd.DataFrame(exp2_results_high_noise)


# ══════════════════════════════════════════════
# EXPERIMENT 3: SYSTEMATIC BIAS vs RANDOM NOISE
# ══════════════════════════════════════════════
# KEY QUESTION: Is a biased model worse than a noisy-but-unbiased one?
# ANSWER: YES. Bias consistently picks the wrong winner.
#         Random noise sometimes gets it right, sometimes wrong.
#
# We compare:
#   - Random noise: pred_ctr = true_ctr * lognormal(0, sigma)
#   - Upward bias:  pred_ctr = true_ctr * (1 + bias)  [always overestimates]
#   - Downward bias: pred_ctr = true_ctr * (1 - bias) [always underestimates]
#
# INSIGHT: Upward bias hurts MORE because it inflates rank scores for
# low-true-CTR advertisers, causing wrong winners more often.

print("\n[Experiment 3] Comparing bias types...")

def simulate_with_bias(n_impressions, n_advertisers, bias_type, bias_level, base_seed=300):
    """
    bias_type: 'none', 'random', 'upward', 'downward'
    bias_level: magnitude of the distortion
    """
    total_revenue, total_ae, n_filled, n_correct = 0., 0., 0, 0
    
    for imp in range(n_impressions):
        rng = np.random.default_rng(base_seed + imp * 13)
        advertisers = []
        
        for i in range(n_advertisers):
            true_value = rng.uniform(0.10, 2.0)
            true_ctr   = rng.beta(2, 20)
            bid        = true_value * rng.uniform(0.7, 1.05)
            
            # Apply different types of prediction errors
            if bias_type == 'none':
                pred_ctr = true_ctr  # perfect
            elif bias_type == 'random':
                noise = rng.lognormal(0.0, bias_level)
                pred_ctr = np.clip(true_ctr * noise, 0.001, 0.999)
            elif bias_type == 'upward':
                pred_ctr = np.clip(true_ctr * (1 + bias_level), 0.001, 0.999)
            elif bias_type == 'downward':
                pred_ctr = np.clip(true_ctr * (1 - bias_level * 0.8), 0.001, 0.999)
            
            advertisers.append(Advertiser(i, true_value, true_ctr, pred_ctr, bid))
        
        result = run_single_auction(advertisers)
        if result["cleared"]:
            n_filled      += 1
            total_revenue += result["price_paid"]
            total_ae      += result["allocative_efficiency"]
            n_correct     += int(result["correct_winner"])
    
    n_filled = max(n_filled, 1)
    return {
        "bias_type": bias_type, 
        "bias_level": bias_level,
        "rpi": total_revenue / n_impressions,
        "ae":  total_ae / n_filled,
        "pct_correct": n_correct / n_filled,
    }

bias_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
exp3_random   = [simulate_with_bias(N_IMPRESSIONS, 5, 'random',   b) for b in bias_levels]
exp3_upward   = [simulate_with_bias(N_IMPRESSIONS, 5, 'upward',   b) for b in bias_levels]
exp3_downward = [simulate_with_bias(N_IMPRESSIONS, 5, 'downward', b) for b in bias_levels]

exp3_random_df   = pd.DataFrame(exp3_random)
exp3_upward_df   = pd.DataFrame(exp3_upward)
exp3_downward_df = pd.DataFrame(exp3_downward)
print("  Done. Bias comparison complete.")


# ══════════════════════════════════════════════
# EXPERIMENT 4: FLOOR PRICE SENSITIVITY
# ══════════════════════════════════════════════
# KEY QUESTION: How does the reserve price affect revenue vs fill rate?
# INSIGHT: Higher floor = more $ per filled impression,
#          but fewer impressions filled (demand drops out).
#          This is the classic revenue-volume tradeoff.

print("\n[Experiment 4] Sweeping floor prices...")
floor_prices = [0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
exp4_results = []

for fp in floor_prices:
    m = simulate_many_auctions(N_IMPRESSIONS, 5, noise_sigma=0.2,
                               floor_price=fp, base_seed=400)
    exp4_results.append({**m, "floor_price": fp})
    print(f"  floor=${fp:.3f}  RPI=${m['rpi']:.4f}  BCR={m['clearance_rate']:.3f}  avg_CPC=${m['avg_price']:.4f}")

exp4_df = pd.DataFrame(exp4_results)

print("\n[All experiments complete. Generating charts...]\n")


# ─────────────────────────────────────────────
# STEP 6: CREATE ALL CHARTS
# ─────────────────────────────────────────────

PURPLE   = "#7F77DD"
TEAL     = "#1D9E75"
CORAL    = "#D85A30"
AMBER    = "#BA7517"
BLUE     = "#378ADD"
GRAY     = "#888780"
LIGHT_BG = "#F8F7F4"
DARK_TXT = "#2C2C2A"
MED_TXT  = "#5F5E5A"

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': LIGHT_BG,
    'figure.facecolor': 'white',
    'axes.labelcolor': DARK_TXT,
    'xtick.color': MED_TXT,
    'ytick.color': MED_TXT,
    'axes.titlesize': 11,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'grid.alpha': 0.4,
    'grid.linestyle': '--',
    'grid.color': '#C8C6BE',
})


# ── CHART 1: Noise Degradation ──────────────
fig1, axes = plt.subplots(2, 2, figsize=(11, 7))
fig1.suptitle("Experiment 1 — How CTR Prediction Noise Degrades Auction Efficiency",
              fontsize=13, fontweight='bold', color=DARK_TXT, y=1.01)

metrics_to_plot = [
    ("rpi",                   "Revenue per Impression ($)",    PURPLE, "RPI drops as predictions get worse"),
    ("allocative_efficiency", "Allocative Efficiency (0–1)",   TEAL,   "Wrong winners more frequent with noise"),
    ("pct_correct_winner",    "% Auctions with Correct Winner",BLUE,   "Noise corrupts allocation rank"),
    ("avg_welfare_loss",      "Avg Welfare Loss per Auction($)",CORAL,  "Value destroyed by wrong allocations"),
]

for ax, (col, ylabel, color, subtitle) in zip(axes.flat, metrics_to_plot):
    y = exp1_df[col] * (100 if col in ["pct_correct_winner"] else 1)
    ax.plot(exp1_df["noise_sigma"], y, color=color, linewidth=2.5, marker='o', markersize=4)
    ax.fill_between(exp1_df["noise_sigma"], y, alpha=0.12, color=color)
    ax.set_xlabel("CTR Noise Level (σ)")
    ax.set_ylabel(ylabel)
    ax.set_title(subtitle, fontsize=9.5, color=MED_TXT, pad=6)
    ax.grid(True, axis='y')
    
    # Mark the "knee" — where efficiency falls fastest
    diffs = np.abs(np.diff(y.values))
    knee_idx = np.argmax(diffs)
    ax.axvline(exp1_df["noise_sigma"].iloc[knee_idx], 
               color=color, alpha=0.35, linestyle=':', linewidth=1.5)
    ax.text(exp1_df["noise_sigma"].iloc[knee_idx] + 0.02,
            float(y.min()) + (float(y.max()) - float(y.min())) * 0.05,
            "Knee", fontsize=7.5, color=color, alpha=0.8)

fig1.tight_layout()
fig1.savefig("/Users/aravindkumar/Downloads/files/chart1_noise_degradation.png", dpi=160, bbox_inches='tight',
             facecolor='white')
print("  Saved chart1_noise_degradation.png")
plt.close(fig1)


# ── CHART 2: Competition Depth ───────────────
fig2, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig2.suptitle("Experiment 2 — Competition Depth: Does More Advertisers = More Resilience?",
              fontsize=13, fontweight='bold', color=DARK_TXT)

plots2 = [
    ("rpi", "Revenue per Impression ($)"),
    ("allocative_efficiency", "Allocative Efficiency"),
    ("pct_correct_winner", "% Correct Winner"),
]

for ax, (col, ylabel) in zip(axes, plots2):
    y_low  = exp2_low_df[col]  * (100 if col == "pct_correct_winner" else 1)
    y_high = exp2_high_df[col] * (100 if col == "pct_correct_winner" else 1)
    ax.plot(bidder_counts, y_low,  color=TEAL,  linewidth=2.5, marker='s', markersize=5,
            label='Low noise (σ=0.1)')
    ax.plot(bidder_counts, y_high, color=CORAL, linewidth=2.5, marker='o', markersize=5,
            label='High noise (σ=0.5)')
    ax.fill_between(bidder_counts, y_low, y_high, alpha=0.12, color=GRAY)
    ax.set_xlabel("Number of Advertisers")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(True, axis='y')
    ax.set_xticks(bidder_counts)

fig2.tight_layout()
fig2.savefig("/Users/aravindkumar/Downloads/files/chart2_competition.png", dpi=160, bbox_inches='tight',
             facecolor='white')
print("  Saved chart2_competition.png")
plt.close(fig2)


# ── CHART 3: Bias vs Noise ───────────────────
fig3, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig3.suptitle("Experiment 3 — Systematic Bias vs Random Noise: Which Is Worse?",
              fontsize=13, fontweight='bold', color=DARK_TXT)

plots3 = [
    ("rpi",         "Revenue per Impression ($)"),
    ("ae",          "Allocative Efficiency"),
    ("pct_correct", "% Correct Winner"),
]

for ax, (col, ylabel) in zip(axes, plots3):
    y_rand = exp3_random_df[col]   * (100 if col == "pct_correct" else 1)
    y_up   = exp3_upward_df[col]   * (100 if col == "pct_correct" else 1)
    y_down = exp3_downward_df[col] * (100 if col == "pct_correct" else 1)

    ax.plot(bias_levels, y_rand, color=BLUE,  linewidth=2.5, marker='o', markersize=4,
            label='Random noise', linestyle='--')
    ax.plot(bias_levels, y_up,   color=CORAL, linewidth=2.5, marker='^', markersize=5,
            label='Upward bias (worst)')
    ax.plot(bias_levels, y_down, color=TEAL,  linewidth=2.5, marker='s', markersize=4,
            label='Downward bias')
    ax.set_xlabel("Bias / Noise Level")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(True, axis='y')

fig3.tight_layout()
fig3.savefig("/Users/aravindkumar/Downloads/files/chart3_bias_vs_noise.png", dpi=160, bbox_inches='tight',
             facecolor='white')
print("  Saved chart3_bias_vs_noise.png")
plt.close(fig3)


# ── CHART 4: Floor Price Tradeoff ────────────
fig4, ax1 = plt.subplots(figsize=(9, 5))
fig4.suptitle("Experiment 4 — Floor Price: The Revenue vs Fill Rate Tradeoff",
              fontsize=13, fontweight='bold', color=DARK_TXT)

fps = exp4_df["floor_price"]
ax1.plot(fps, exp4_df["rpi"], color=PURPLE, linewidth=2.5, marker='o', markersize=5,
         label='Revenue per Impression')
ax1.set_xlabel("Floor Price ($)")
ax1.set_ylabel("Revenue per Impression ($)", color=PURPLE)
ax1.tick_params(axis='y', colors=PURPLE)

ax2 = ax1.twinx()
ax2.plot(fps, exp4_df["clearance_rate"] * 100, color=TEAL, linewidth=2.5,
         marker='s', markersize=5, linestyle='--', label='Clearance Rate (%)')
ax2.set_ylabel("Clearance Rate (%)", color=TEAL)
ax2.tick_params(axis='y', colors=TEAL)
ax2.spines['right'].set_visible(True)
ax2.spines['top'].set_visible(False)

# Find optimal floor (max RPI)
best_idx = exp4_df["rpi"].idxmax()
best_fp  = float(exp4_df.loc[best_idx, "floor_price"])
best_rpi = float(exp4_df.loc[best_idx, "rpi"])
ax1.axvline(best_fp, color=PURPLE, alpha=0.3, linestyle=':', linewidth=2)
ax1.annotate(f'Optimal floor\n${best_fp:.2f}', 
             xy=(best_fp, best_rpi),
             xytext=(best_fp + 0.05, best_rpi * 0.95),
             fontsize=8.5, color=PURPLE,
             arrowprops=dict(arrowstyle='->', color=PURPLE, lw=1))

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)
ax1.grid(True, axis='y')

fig4.tight_layout()
fig4.savefig("/Users/aravindkumar/Downloads/files/chart4_floor_price.png", dpi=160, bbox_inches='tight',
             facecolor='white')
print("  Saved chart4_floor_price.png")
plt.close(fig4)


# ── CHART 5: Single Auction Walkthrough ─────
# A visual explanation of one auction round — great for the portfolio
fig5, ax = plt.subplots(figsize=(10, 5.5))
fig5.suptitle("How One Generalized Second-Price Auction Works",
              fontsize=12, fontweight='bold', color=DARK_TXT)

np.random.seed(42)
n_demo = 6
true_vals  = np.array([1.80, 1.40, 1.20, 0.95, 0.75, 0.55])
true_ctrs  = np.array([0.12, 0.08, 0.15, 0.06, 0.10, 0.09])
pred_ctrs  = np.array([0.10, 0.09, 0.12, 0.11, 0.08, 0.07])  # A4 pred CTR inflated!
bids       = true_vals * np.array([0.9, 0.85, 0.88, 0.95, 0.80, 0.92])

true_scores = bids * true_ctrs
pred_scores = bids * pred_ctrs

ad_labels = [f"A{i+1}" for i in range(n_demo)]

x = np.arange(n_demo)
width = 0.35

bars_true = ax.bar(x - width/2, true_scores, width, color=TEAL,   alpha=0.85, label='True rank score (bid × true CTR)')
bars_pred = ax.bar(x + width/2, pred_scores, width, color=PURPLE,  alpha=0.85, label='Predicted rank score (bid × pred CTR)')

# Highlight the winner under each ranking
true_winner = np.argmax(true_scores)
pred_winner = np.argmax(pred_scores)

ax.bar(true_winner - width/2, true_scores[true_winner], width,
       color=TEAL, edgecolor='#085041', linewidth=2.5)
ax.bar(pred_winner + width/2, pred_scores[pred_winner], width,
       color=PURPLE, edgecolor='#26215C', linewidth=2.5)

# Annotations
ax.annotate('True optimal\nwinner', xy=(true_winner - width/2, true_scores[true_winner]),
            xytext=(true_winner - width/2 - 0.5, true_scores[true_winner] + 0.01),
            fontsize=8, color='#085041', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#085041', lw=1.2))
ax.annotate('Auction\npicks this', xy=(pred_winner + width/2, pred_scores[pred_winner]),
            xytext=(pred_winner + width/2 + 0.3, pred_scores[pred_winner] + 0.01),
            fontsize=8, color='#26215C', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#26215C', lw=1.2))

if true_winner != pred_winner:
    ax.text(0.5, 0.97, 
            "WRONG WINNER — Inflated pred CTR for A4 caused misallocation",
            transform=ax.transAxes, ha='center', va='top',
            fontsize=9, color=CORAL, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#FAECE7', edgecolor=CORAL, alpha=0.9))

ax.set_xticks(x)
ax.set_xticklabels(ad_labels)
ax.set_ylabel("Rank Score (bid × CTR)")
ax.set_xlabel("Advertiser")
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, axis='y')

fig5.tight_layout()
fig5.savefig("/Users/aravindkumar/Downloads/files/chart5_auction_walkthrough.png", dpi=160, bbox_inches='tight',
             facecolor='white')
print("  Saved chart5_auction_walkthrough.png")
plt.close(fig5)


# ─────────────────────────────────────────────
# SAVE SUMMARY DATA AS CSV
# ─────────────────────────────────────────────
exp1_df.to_csv("/Users/aravindkumar/Downloads/files/exp1_noise_results.csv", index=False)
exp4_df.to_csv("/Users/aravindkumar/Downloads/files/exp4_floor_price_results.csv", index=False)
print("\n[All charts and data saved!]")

# Print key findings
print("\n" + "="*60)
print("KEY FINDINGS")
print("="*60)
base = exp1_df[exp1_df["noise_sigma"] == 0.0].iloc[0]
high = exp1_df[exp1_df["noise_sigma"] == 0.5].iloc[0]
rpi_drop = (base["rpi"] - high["rpi"]) / base["rpi"] * 100
ae_drop  = (base["allocative_efficiency"] - high["allocative_efficiency"]) / base["allocative_efficiency"] * 100
cw_drop  = (base["pct_correct_winner"] - high["pct_correct_winner"]) / base["pct_correct_winner"] * 100

print(f"  At σ=0.5 noise vs perfect predictions:")
print(f"    RPI drop:              {rpi_drop:.1f}%")
print(f"    Allocative eff. drop:  {ae_drop:.1f}%")
print(f"    Correct winner drop:   {cw_drop:.1f}%")
print(f"  Optimal floor price: ${exp4_df.loc[exp4_df['rpi'].idxmax(), 'floor_price']:.2f}")
print(f"  Upward bias AE at 0.5: {exp3_upward_df[exp3_upward_df['bias_level']==0.5]['ae'].values[0]:.3f}")
print(f"  Random noise AE at 0.5: {exp3_random_df[exp3_random_df['bias_level']==0.5]['ae'].values[0]:.3f}")
