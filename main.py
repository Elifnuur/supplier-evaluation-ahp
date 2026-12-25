"""Supplier evaluation and ranking with AHP weights.

Run from this folder with:   python main.py
Interactive demo (optional): streamlit run app.py
Requirements: pandas, numpy, matplotlib  (app.py also needs streamlit)

Steps
 1. Read and validate the procurement dataset
 2. Order-level indicators (saving, defect rate, lead time)
 3. Supplier-level indicators
 4. AHP criterion weights and consistency check
 5. Min-max normalisation and weighted final score
 6. Sensitivity analysis (weight scenarios + one-at-a-time)
 7. Year trend analysis (2022 vs 2023)
 8. Item category breakdown
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_FILE = BASE_DIR / "data" / "procurement_kpi.csv"

CRITERIA = ["Fiyat tasarrufu", "Teslimat performansı", "Kalite", "Uygunluk"]

# AHP pairwise comparison matrix (project judgment; validate with experts)
# Row criterion vs column criterion, Saaty 1-9 scale.
COMPARISON_MATRIX = np.array([
    #  Fiyat Teslim Kalite Uygun
    [1,   2,   1/2, 2],   # Fiyat tasarrufu
    [1/2, 1,   1/2, 2],   # Teslimat performansı
    [2,   2,   1,   3],   # Kalite
    [1/2, 1/2, 1/3, 1],   # Uygunluk
], dtype=float)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12}

# Inside the delivery criterion, two sub-indicators share the weight equally.
DELIVERY_SUB_WEIGHTS = {"Delivered_Rate_%": 0.5, "Avg_Lead_Time_Days": 0.5}


# ---------------------------------------------------------------- data
def load_data(path=None):
    df = pd.read_csv(path or DATA_FILE, parse_dates=["Order_Date", "Delivery_Date"])
    required = {"PO_ID", "Supplier", "Order_Date", "Delivery_Date", "Item_Category",
                "Order_Status", "Quantity", "Unit_Price", "Negotiated_Price",
                "Defective_Units", "Compliance"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Veri setinde gerekli sütunlar eksik: {sorted(missing)}")

    # Order-level indicators
    df["Original_Total_Value"] = df["Unit_Price"] * df["Quantity"]
    df["Total_Saving"] = (df["Unit_Price"] - df["Negotiated_Price"]) * df["Quantity"]
    df["Defect_Rate_%"] = np.where(df["Quantity"].ne(0),
                                   df["Defective_Units"] / df["Quantity"] * 100, np.nan)
    df["Lead_Time_Days"] = (df["Delivery_Date"] - df["Order_Date"]).dt.days
    # Lead time is used only for fully delivered orders with a valid (non-negative) duration.
    valid_lt = (df["Order_Status"] == "Delivered") & (df["Lead_Time_Days"] >= 0)
    df["Lead_Time_Valid"] = df["Lead_Time_Days"].where(valid_lt)
    df["Order_Year"] = df["Order_Date"].dt.year
    return df


# ---------------------------------------------------------------- model
def ahp_weights(matrix=COMPARISON_MATRIX):
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    idx = np.argmax(eigenvalues.real)
    lambda_max = float(eigenvalues[idx].real)
    w = eigenvectors[:, idx].real
    w = w / w.sum()
    n = matrix.shape[0]
    ci = (lambda_max - n) / (n - 1)
    cr = ci / RANDOM_INDEX[n]
    return w, lambda_max, ci, cr


def supplier_indicators(df):
    """Supplier-level performance indicators for any subset of orders."""
    g = df.groupby("Supplier")
    s = pd.DataFrame({
        "Order_Count": g["PO_ID"].count(),
        "Delivered_Rate_%": g["Order_Status"].apply(lambda x: (x == "Delivered").mean() * 100),
        "Avg_Lead_Time_Days": g["Lead_Time_Valid"].mean(),
        "Lead_Time_Std_Days": g["Lead_Time_Valid"].std(),
        "Lead_Time_Obs": g["Lead_Time_Valid"].count(),
        "Avg_Known_Defect_Rate": g["Defect_Rate_%"].mean(),
        "Defect_Data_Coverage_%": g["Defective_Units"].count() / g["PO_ID"].count() * 100,
        "Non_Compliance_Rate_%": g["Compliance"].apply(lambda x: (x == "No").mean() * 100),
        "Weighted_Saving_%": g["Total_Saving"].sum() / g["Original_Total_Value"].sum() * 100,
    })
    return s


def _minmax(series, benefit=True):
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(1.0, index=series.index)
    if benefit:                       # yüksek = iyi
        return (series - lo) / (hi - lo)
    return (hi - series) / (hi - lo)  # düşük = iyi


def criterion_scores(ind):
    """Normalised 0-1 score per criterion (1 = best)."""
    delivery = (DELIVERY_SUB_WEIGHTS["Delivered_Rate_%"] * _minmax(ind["Delivered_Rate_%"], True)
                + DELIVERY_SUB_WEIGHTS["Avg_Lead_Time_Days"] * _minmax(ind["Avg_Lead_Time_Days"], False))
    return pd.DataFrame({
        "Fiyat tasarrufu": _minmax(ind["Weighted_Saving_%"], True),
        "Teslimat performansı": delivery,
        "Kalite": _minmax(ind["Avg_Known_Defect_Rate"], False),
        "Uygunluk": _minmax(ind["Non_Compliance_Rate_%"], False),
    })


def final_scores(scores, weights):
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return (scores[CRITERIA]
            .mul(w, axis=1)
            .sum(axis=1))


def rank_suppliers(df, weights):
    ind = supplier_indicators(df)
    sc = criterion_scores(ind)
    sc["Final_Score"] = final_scores(sc, weights)
    sc = sc.sort_values("Final_Score", ascending=False)
    sc["Rank"] = range(1, len(sc) + 1)
    return ind, sc


# ---------------------------------------------------------------- main
def main():
    import matplotlib.pyplot as plt

    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_data()
    print(f"VERİ SETİ BOYUTU: {df.shape[0]} kayıt")
    print("\nEKSİK DEĞERLER:\n", df[["Delivery_Date", "Defective_Units"]].isna().sum())
    print("Negatif teslim süresi (veri hatası, dışlandı):", int((df["Lead_Time_Days"] < 0).sum()))

    # --- AHP weights
    weights, lambda_max, ci, cr = ahp_weights()
    weights_df = pd.DataFrame({"Criterion": CRITERIA, "Weight": weights,
                               "Weight_Percent": weights * 100})

    # --- Base ranking
    ind, ranking = rank_suppliers(df, weights)
    ind = ind.loc[ranking.index]

    ind.to_csv(RESULTS_DIR / "supplier_performance_summary.csv", encoding="utf-8-sig")
    weights_df.to_csv(RESULTS_DIR / "ahp_criterion_weights.csv", index=False, encoding="utf-8-sig")
    ranking.to_csv(RESULTS_DIR / "ahp_supplier_ranking.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_data = ranking.sort_values("Final_Score")
    ax.barh(plot_data.index, plot_data["Final_Score"])
    ax.set_title("AHP Tabanlı Tedarikçi Performans Sıralaması")
    ax.set_xlabel("AHP Nihai Puanı")
    ax.set_ylabel("Tedarikçi")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ahp_supplier_ranking.png", dpi=200)
    plt.close(fig)

    # --- Sensitivity a) scenarios
    scenarios = {
        "S0 - Temel AHP": weights,
        "S1 - Eşit ağırlık": [0.25, 0.25, 0.25, 0.25],
        "S2 - Maliyet odaklı": [0.55, 0.15, 0.20, 0.10],
        "S3 - Teslimat odaklı": [0.15, 0.55, 0.20, 0.10],
        "S4 - Kalite odaklı": [0.15, 0.15, 0.60, 0.10],
        "S5 - Uygunluk odaklı": [0.15, 0.15, 0.20, 0.50],
    }
    scenario_weights = pd.DataFrame({k: np.asarray(v) / np.sum(v) for k, v in scenarios.items()},
                                    index=CRITERIA).T
    scenario_scores = pd.DataFrame({k: final_scores(ranking, v) for k, v in scenarios.items()})
    scenario_scores = scenario_scores.loc[ranking.index]
    scenario_ranks = scenario_scores.rank(ascending=False, method="min").astype(int)
    scenario_weights.to_csv(RESULTS_DIR / "sensitivity_scenario_weights.csv", encoding="utf-8-sig")
    scenario_scores.to_csv(RESULTS_DIR / "sensitivity_scenario_scores.csv", encoding="utf-8-sig")
    scenario_ranks.to_csv(RESULTS_DIR / "sensitivity_scenario_ranks.csv", encoding="utf-8-sig")

    # --- Sensitivity b) one-at-a-time
    rows = []
    for i, label in enumerate(CRITERIA):
        others = np.delete(weights, i)
        for s in np.round(np.linspace(0, 1, 101), 2):
            w = np.empty(4)
            w[i] = s
            w[np.arange(4) != i] = others / others.sum() * (1 - s)
            for sup, val in final_scores(ranking, w).items():
                rows.append({"Criterion": label, "Weight": s, "Supplier": sup, "Score": val})
    oat = pd.DataFrame(rows)
    oat.to_csv(RESULTS_DIR / "sensitivity_one_at_a_time.csv", index=False, encoding="utf-8-sig")

    leader_rows = []
    for i, label in enumerate(CRITERIA):
        sub = oat[oat["Criterion"] == label]
        leaders = sub.loc[sub.groupby("Weight")["Score"].idxmax()].set_index("Weight")["Supplier"]
        changes = leaders[leaders != leaders.shift()]
        leader_rows.append({"Criterion": label, "Base_Weight": round(float(weights[i]), 4),
                            "Leader_Changes": "; ".join(f"w={k:.2f}: {v}" for k, v in changes.items())})
    leader_df = pd.DataFrame(leader_rows)
    leader_df.to_csv(RESULTS_DIR / "sensitivity_leader_ranges.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, (i, label) in zip(axes.ravel(), enumerate(CRITERIA)):
        sub = oat[oat["Criterion"] == label]
        for sup in ranking.index:
            d = sub[sub["Supplier"] == sup]
            ax.plot(d["Weight"], d["Score"], label=sup, linewidth=1.8)
        ax.axvline(weights[i], color="grey", linestyle="--", linewidth=1)
        ax.set_title(f"{label} ağırlığı değişirse")
        ax.set_xlabel("Kriter ağırlığı (kesikli çizgi: temel AHP)")
        ax.set_ylabel("Nihai puan")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Duyarlılık Analizi: Tek Kriter Ağırlığı Değişimi")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(RESULTS_DIR / "sensitivity_one_at_a_time.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(scenario_ranks.columns))
    for sup in scenario_ranks.index:
        ax.plot(x, scenario_ranks.loc[sup], marker="o", linewidth=2, label=sup)
    ax.set_xticks(x)
    ax.set_xticklabels(scenario_ranks.columns, rotation=20, ha="right")
    ax.invert_yaxis()
    ax.set_yticks(range(1, len(scenario_ranks) + 1))
    ax.set_ylabel("Sıra (1 = en iyi)")
    ax.set_title("Ağırlık Senaryolarına Göre Tedarikçi Sıralaması")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sensitivity_scenario_ranks.png", dpi=200)
    plt.close(fig)

    # --- Year trend (2024 has only 2 orders, so 2022 and 2023 are compared)
    year_ind, year_rank = [], []
    for year in (2022, 2023):
        i_y, r_y = rank_suppliers(df[df["Order_Year"] == year], weights)
        year_ind.append(i_y.assign(Year=year))
        year_rank.append(r_y[["Final_Score", "Rank"]].assign(Year=year))
    year_ind = pd.concat(year_ind).reset_index().set_index(["Supplier", "Year"]).sort_index()
    year_rank = pd.concat(year_rank).reset_index().pivot(index="Supplier", columns="Year",
                                                          values=["Final_Score", "Rank"])
    year_rank = year_rank.loc[ranking.index]
    year_ind.to_csv(RESULTS_DIR / "trend_year_indicators.csv", encoding="utf-8-sig")
    year_rank.to_csv(RESULTS_DIR / "trend_year_ranking.csv", encoding="utf-8-sig")

    metrics = [("Weighted_Saving_%", "Ağırlıklı tasarruf (%)"),
               ("Delivered_Rate_%", "Teslim edilen sipariş (%)"),
               ("Avg_Known_Defect_Rate", "Bilinen kusur oranı (%)"),
               ("Non_Compliance_Rate_%", "Uygunsuzluk oranı (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    yi = year_ind.reset_index()
    for ax, (col, title) in zip(axes.ravel(), metrics):
        for sup in ranking.index:
            d = yi[yi["Supplier"] == sup]
            ax.plot(d["Year"].astype(str), d[col], marker="o", linewidth=2, label=sup)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Tedarikçi Performansının Yıllara Göre Değişimi (2022–2023)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(RESULTS_DIR / "trend_year_indicators.png", dpi=200)
    plt.close(fig)

    # --- Item category breakdown
    cat_scores = {}
    for cat, d in df.groupby("Item_Category"):
        _, r_c = rank_suppliers(d, weights)
        cat_scores[cat] = r_c["Final_Score"]
    cat_scores = pd.DataFrame(cat_scores).loc[ranking.index]
    cat_ranks = cat_scores.rank(ascending=False, method="min").astype(int)
    cat_counts = pd.crosstab(df["Supplier"], df["Item_Category"]).loc[ranking.index]
    cat_scores.to_csv(RESULTS_DIR / "category_scores.csv", encoding="utf-8-sig")
    cat_ranks.to_csv(RESULTS_DIR / "category_ranks.csv", encoding="utf-8-sig")
    cat_counts.to_csv(RESULTS_DIR / "category_order_counts.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    im = ax.imshow(cat_scores.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(cat_scores.shape[1]))
    ax.set_xticklabels(cat_scores.columns)
    ax.set_yticks(range(cat_scores.shape[0]))
    ax.set_yticklabels(cat_scores.index)
    for r in range(cat_scores.shape[0]):
        for c in range(cat_scores.shape[1]):
            v = cat_scores.iat[r, c]
            ax.text(c, r, f"{v:.2f}\n({cat_ranks.iat[r, c]}.)", ha="center", va="center",
                    fontsize=9, color="white" if v > 0.6 else "black")
    ax.set_title("Ürün Kategorisine Göre AHP Puanı (parantez: kategori içi sıra)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "category_scores.png", dpi=200)
    plt.close(fig)

    # --- Console report
    pd.set_option("display.width", 160)
    print("\nAHP KRİTER AĞIRLIKLARI:\n", weights_df.round(4).to_string(index=False))
    print(f"\nLambda max={lambda_max:.4f}, CI={ci:.4f}, CR={cr:.4f}")
    print("\nTEDARİKÇİ GÖSTERGELERİ:\n", ind.round(2).to_string())
    print("\nTEDARİKÇİ SIRALAMASI:\n", ranking.round(4).to_string())
    print("\nSENARYO SIRALAMALARI:\n", scenario_ranks.to_string())
    print("\nLİDER DEĞİŞİM NOKTALARI:\n", leader_df.to_string(index=False))
    print("\nYILLARA GÖRE SIRALAMA:\n", year_rank.round(4).to_string())
    print("\nKATEGORİ BAZINDA SIRA:\n", cat_ranks.to_string())
    print(f"\nSonuçlar kaydedildi: {RESULTS_DIR}")
    print("Not: Teslimat kriteri = %50 teslim edilen sipariş oranı + %50 ortalama teslim süresi.")


if __name__ == "__main__":
    main()
