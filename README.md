# Supplier Evaluation and Ranking with AHP

A small decision-support tool that ranks five suppliers on price, delivery, quality and compliance, using 777 purchase orders. It includes an interactive app where you can change the weights and watch the ranking move.

Course project, Supply Chain Management, Pamukkale University, Fall 2026. The app and charts are in Turkish.

## How it works

1. Calculate four indicators for each supplier from the order data.
2. Set the criterion weights with AHP pairwise comparisons (consistency ratio 0.026, below the usual 0.10 limit).
3. Scale each indicator to 0–1 and combine them into one score.
4. Test the ranking with six weight scenarios, by year and by product category.

| Criterion | Weight | Measured as |
|---|---:|---|
| Quality | 0.418 | Average defect rate |
| Price saving | 0.271 | Negotiated saving / original order value |
| Delivery | 0.191 | Half delivered-order rate, half average lead time |
| Compliance | 0.120 | Share of non-compliant orders |

## Results

| Rank | Supplier | Score |
|---:|---|---:|
| 1 | Alpha_Inc | 0.816 |
| 2 | Epsilon_Group | 0.665 |
| 3 | Gamma_Co | 0.535 |
| 4 | Beta_Supplies | 0.490 |
| 5 | Delta_Logistics | 0.079 |

- The supplier with the biggest savings (Beta_Supplies) is only fourth, because its defect and non-compliance rates are high.
- Alpha_Inc stays first and Delta_Logistics stays last in all six weight scenarios. Alpha_Inc loses first place only if the weight of price reaches 0.60 or the weight of compliance reaches 0.61.
- The overall ranking hides a change over time: Alpha_Inc was first in 2022 but fourth in 2023.

![Ranking by weight scenario](results/sensitivity_scenario_ranks.png)

## How to run

```bash
pip install -r requirements.txt
python main.py            # recreates every table and chart in results/
streamlit run app.py      # opens the interactive app
```

## Limitations

- The pairwise comparisons are my own judgement. In a real company they should come from the purchasing team.
- Scores are relative to these five suppliers. Savings are close to each other (7.8% to 8.3%), and 0–1 scaling makes such small gaps look large.
- 17.5% of orders have no defect data. They are left out of the defect rate and are not counted as zero defects.
- The data has no promised delivery date, so on-time delivery cannot be measured.

## Data

[Procurement KPI Analysis Dataset](https://www.kaggle.com/datasets/shahriarkabir/procurement-kpi-analysis-dataset) by Shahriar Kabir on Kaggle, CC0 (public domain).
