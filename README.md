# Amazon Ads — Bid Landscape & Auction Simulator

A simulation of Amazon Sponsored Products' **Generalized Second Price (GSP) auction engine**, built to explore how CTR model quality, competition depth, and floor pricing affect auction efficiency and revenue outcomes.

---

## Why I Built This

Ad auctions are at the core of how platforms like Amazon, Google, and Meta monetize their inventory. The quality of the CTR prediction model directly determines who wins each auction — and whether that outcome is good for the platform, the advertiser, and the user.

This project simulates thousands of auctions under different conditions to quantify exactly how much model degradation costs, and where the biggest efficiency losses come from.

---

## How the Auction Works

Amazon uses a **Generalized Second Price (GSP)** mechanism:

1. Each advertiser submits a bid (max CPC they're willing to pay)
2. The system computes a **rank score** = `bid × predicted CTR`
3. The highest rank score wins the slot
4. The winner pays: `(2nd place rank score / winner's predicted CTR) + $0.01`

This structure incentivizes truthful bidding — your best strategy is to bid your true value.

---

## Experiments

### Experiment 1 — CTR Noise vs Auction Efficiency
Swept prediction noise from σ=0 (perfect) to σ=1.5 (poor model) and measured degradation across 4 metrics.

![Chart 1](chart1_noise_degradation.png)

**Finding:** At σ=0.5, RPI drops significantly and correct winner rate falls — meaning the platform is both earning less and showing less relevant ads.

---

### Experiment 2 — Competition Depth
Tested whether having more advertisers in the auction buffers against poor CTR predictions.

![Chart 2](chart2_competition.png)

**Finding:** More competition improves revenue and efficiency, but does not fully compensate for a bad model — especially under high noise.

---

### Experiment 3 — Systematic Bias vs Random Noise
Compared three types of prediction errors: random noise, upward bias, and downward bias.

![Chart 3](chart3_bias_vs_noise.png)

**Finding:** Upward bias is the most damaging. A model that consistently overestimates CTR inflates rank scores for low-quality advertisers, causing systematic misallocation — something random noise does not do as severely.

---

### Experiment 4 — Floor Price Sensitivity
Analyzed the revenue-volume tradeoff as reserve price increases.

![Chart 4](chart4_floor_price.png)

**Finding:** There is an optimal floor price beyond which advertiser drop-off outweighs the higher per-impression revenue. The simulation identifies this inflection point.

---

### Bonus — Single Auction Walkthrough
A visual breakdown of one auction round showing true vs predicted rank scores and how a wrong winner gets selected.

![Chart 5](chart5_auction_walkthrough.png)

---

## Key Metrics Tracked

| Metric | Description |
|---|---|
| **RPI** | Revenue Per Impression — total $ earned per auction |
| **Allocative Efficiency** | Did the highest-value advertiser win? (1.0 = perfect) |
| **Correct Winner Rate** | % of auctions where the model picked the right winner |
| **Welfare Loss** | Value destroyed when the wrong advertiser wins |
| **Clearance Rate** | % of impressions that had a winning bid above floor |

---

## Tech Stack

- **Python** — core simulation logic
- **NumPy** — statistical distributions (Beta, Lognormal)
- **Pandas** — experiment result aggregation
- **Matplotlib** — all visualizations

---

## Skills Demonstrated

- Auction mechanism design (GSP, second-price theory)
- ML model quality impact analysis
- Controlled simulation experiments
- Statistical distributions for realistic data generation
- Data visualization for business insights

---

## Files

| File | Description |
|---|---|
| `auction_simulator.py` | Full simulation code |
| `chart1–5_*.png` | Experiment output charts |
| `exp1_noise_results.csv` | Raw results — noise sweep |
| `exp4_floor_price_results.csv` | Raw results — floor price sweep |
| `Amazon_Ads_Auction_Simulator_Portfolio.pdf` | Portfolio writeup |
