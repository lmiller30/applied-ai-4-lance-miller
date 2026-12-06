# Walmart Fulfillment Optimization Engine

**Phase 1 + Phase 2 | Multi-objective decision support**

This project evaluates hypothetical Walmart omnichannel fulfillment configurations, balancing cost, on-time delivery, inventory availability, and regional service. It uses stores, e-commerce fulfillment centers, and distribution-center replenishment as the operating context.

> **Data disclaimer:** the 120-row dataset is synthetic. It is not Walmart internal data and must not be represented as Walmart operating performance.

## Structure

- `optimization_engine.ipynb` — data validation, constraints, Pareto frontier, decision agent, scenarios, what-if analysis, six charts.
- `data/walmart_fulfillment_scenarios.csv` — 120 synthetic candidate configurations.
- `data/SOURCE_DOCUMENTATION.md` — origin, field definitions, and limitations.
- `images/` — six SVG visualization assets; notebook also generates PNG charts when run.
- `FINAL_RECOMMENDATION.txt` — executive decision brief.
- `requirements.txt` — Python dependencies.

## Business problem

Primary objective: minimize fulfillment cost. Secondary objective: maximize on-time delivery. Regional minimum service is tracked so that a strong overall average does not hide weaker service in a region.

Walmart public materials describe omnichannel fulfillment through stores and e-commerce fulfillment centers, distribution facilities, supply-chain automation, and inventory/transport orchestration. These references inform the business context only; they do not supply the synthetic data: [Walmart supply-chain playbook](https://corporate.walmart.com/news/2025/07/17/walmarts-us-supply-chain-playbook-goes-global-and-its-reinventing-retail-at-scale), [Walmart FY2026 annual report](https://stock.walmart.com/sec-filings/all-sec-filings/content/0000104169-26-000055/wmt-20260131.htm), [Walmart fulfillment orchestration overview](https://tech.walmart.com/content/walmart-global-tech/en_us/blog/post/inside-the-ai-network-orchestrating-walmarts-fastest-holiday-deliveries-yet.html).

## Constraints

1. Store plus e-commerce fulfillment-center capacity covers demand.
2. Distribution-center replenishment capacity covers at least 95% of demand.
3. Inventory fill rate is at least 92%.
4. Fulfillment cost stays within budget.
5. Overall on-time delivery is at least 90%.
6. Minimum regional on-time delivery is at least 82%.

These thresholds are illustrative assumptions, not Walmart policies.

## Phase 1

Validate the data, screen feasible alternatives, calculate the Pareto frontier for cost minimization and on-time maximization, and compare the lowest-cost, highest-service, and normalized balanced alternatives.

## Phase 2

The transparent `DecisionAgent` supports `objective1` (lowest cost), `objective2` (highest on-time), `balanced` (equal-weight min-max normalized score), and `equity` (highest minimum regional on-time, then overall on-time, then cost).

Three scenarios are tested: normal demand, 15% demand surge, and 12% reduction in combined store/FC capacity. A what-if case raises the on-time requirement to 93% and budget by 5%. The system reports no feasible candidate instead of relaxing hard constraints.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab optimization_engine.ipynb
```

Run cells from top to bottom. The notebook reads the CSV and generates six PNG charts in `images/`.

## Limitations

This is an aggregate educational prototype, not a production routing, network-flow, inventory-placement, or labor-scheduling system. The data is synthetic; metrics and constraints are illustrative. Real use requires authorized operational data, calibrated assumptions, historical backtesting, and review of regional service impacts.
