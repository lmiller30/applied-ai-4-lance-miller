# Dataset source documentation

## Origin
`walmart_fulfillment_scenarios.csv` contains 120 synthetic candidate configurations created for this educational project. It was not downloaded from Walmart and contains no internal company, customer, associate, facility, or supplier data.

## Business context
Walmart public materials describe omnichannel fulfillment using stores and e-commerce fulfillment centers, a distribution-facility network, supply-chain automation, and inventory/transport orchestration. Those sources inform the scenario design only; they are not the source of the numerical observations.

## Fields

| Field | Description |
|---|---|
| scenario_id | Unique hypothetical candidate ID |
| demand_orders | Orders in the planning period |
| store_fulfillment_capacity | Store-based fulfillment capacity |
| ecommerce_fc_capacity | E-commerce fulfillment-center capacity |
| dc_replenishment_capacity | Distribution-center replenishment capacity |
| inventory_fill_rate | Share of demand covered by inventory |
| budget_usd | Candidate operating budget |
| fulfillment_cost_usd | Hypothetical total fulfillment cost |
| on_time_delivery_rate | Overall on-time share (0–1) |
| min_region_ontime_rate | Lowest regional on-time share (0–1) |
| avg_delivery_hours | Assumed average delivery duration |
| store_share | Assumed share of fulfillment through stores |
| capacity_coverage | Combined store and FC capacity divided by demand |
| regional_service_gap | Overall-to-minimum-region service gap |

## Intended use and limitations
Demonstrate feasibility screening, Pareto analysis, transparent decision rules, scenario testing, and sensitivity analysis. Results are not claims about Walmart's actual cost, speed, inventory, capacity, or delivery performance.
