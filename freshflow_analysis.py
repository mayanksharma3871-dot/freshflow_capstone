import numpy as np
import csv


file_path = r"freshflow_sales.csv"

with open(file_path, "r", newline="") as file:
    reader = csv.reader(file)

    headers = next(reader)
    rows = list(reader)

raw = np.array(
    [[np.nan if val.strip() == "" else float(val) for val in row] for row in rows],
    dtype=np.float64,
)
raw = np.atleast_2d(raw)
raw_snapshot = raw.copy()

COLUMN_NAMES = (
    "transaction_id", "day_index", "outlet_id", "product_code", "category_code", "quantity",
    "unit_price", "unit_cost", "discount_rate", "stock_before_units", "payment_code", "customer_rating",
)
COL_IDX = {c: i for i, c in enumerate(COLUMN_NAMES)}
OUTLET_NAMES = {1: "Outlet A", 2: "Outlet B", 3: "Outlet C"}
PRODUCT_NAMES = {
    1: "Orange Juice", 2: "Mango Juice", 3: "Apple Juice", 4: "Watermelon Juice",
    5: "Banana Smoothie", 6: "Mixed Fruit Smoothie", 7: "Lemonade", 8: "Iced Tea",
}
CATEGORY_NAMES = {1: "Juice", 2: "Smoothie", 3: "Lemonade", 4: "Tea"}
PAYMENT_NAMES = {1: "Cash", 2: "UPI", 3: "Card", 4: "Other digital payment"}
EXPECTED_CAT_BY_PROD = np.array([0, 1, 1, 1, 1, 2, 2, 3, 4], dtype=np.int64)


def load_csv_via_csv_and_numpy(path):
    with open(path, "r", newline="") as f:
        r = csv.reader(f)
        hdrs = next(r)
        arr = np.atleast_2d(np.array([[np.nan if v.strip() == "" else float(v) for v in row] for row in r], dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"Expected 2D array with 12 columns, got {arr.shape}")
    return hdrs, arr


def is_int(arr):
    with np.errstate(invalid="ignore"):
        return np.isfinite(arr) & (arr == np.floor(arr))


def audit_and_clean(raw_data):
    tid, day, outlet, prod, cat, qty, price, cost, disc, stock, pay, rating = raw_data.T

    tid_ok = is_int(tid) & (tid > 0)
    u_tids, counts = np.unique(tid[tid_ok], return_counts=True)
    dup_ids = u_tids[counts > 1]
    flag_dup = np.isin(tid, dup_ids)

    f_day = (~is_int(day)) | (day < 1) | (day > 30)
    f_out = (~is_int(outlet)) | (~np.isin(outlet, [1, 2, 3]))
    f_prod = (~is_int(prod)) | (~np.isin(prod, np.arange(1, 9)))
    f_cat = (~is_int(cat)) | (~np.isin(cat, [1, 2, 3, 4]))
    p_safe = np.where(~f_prod, prod, 0).astype(np.int64)
    f_cat_mis = (~f_prod) & (~f_cat) & (cat != EXPECTED_CAT_BY_PROD[p_safe])
    f_qty = (~is_int(qty)) | (qty <= 0)
    f_m_price = np.isnan(price)
    f_neg_price = np.isfinite(price) & (price <= 0)
    f_m_cost = np.isnan(cost)
    f_neg_cost = np.isfinite(cost) & (cost < 0)
    f_disc = (~np.isfinite(disc)) | (disc < 0) | (disc > 1)
    f_stock = (~np.isfinite(stock)) | (stock < 0)
    f_pay = (~is_int(pay)) | (~np.isin(pay, [1, 2, 3, 4]))
    f_m_rat = np.isnan(rating)
    f_bad_rat = np.isfinite(rating) & ((rating < 1) | (rating > 5) | (~is_int(rating)))

    f_zero_stk = np.isfinite(stock) & (stock == 0)
    f_hi_disc = np.isfinite(disc) & (disc > 0.25) & (disc <= 1.0)
    f_hi_price = np.zeros(raw_data.shape[0], dtype=bool)
    for p in range(1, 9):
        pm = (p_safe == p) & np.isfinite(price) & (price > 0)
        q25, q75 = np.percentile(price[pm], [25, 75])
        f_hi_price |= pm & (price > q75 + 3.0 * (q75 - q25))

    hard_bad = (
        (~tid_ok) | flag_dup | f_day | f_out | f_prod | f_cat | f_cat_mis | f_qty
        | f_m_price | f_neg_price | f_m_cost | f_neg_cost | f_disc | f_stock | f_pay
    )
    vm = ~hard_bad
    vr = vm & (~f_m_rat) & (~f_bad_rat)

    flags = {
        "missing_unit_price": f_m_price, "missing_unit_cost": f_m_cost, "missing_customer_rating": f_m_rat,
        "duplicate_transaction_id_rows": flag_dup, "zero_or_negative_quantity": f_qty,
        "negative_or_zero_unit_price": f_neg_price, "negative_unit_cost": f_neg_cost,
        "discount_rate_above_1_or_below_0": f_disc, "invalid_customer_rating": f_bad_rat,
        "inconsistent_product_category": f_cat_mis, "unknown_outlet_code": f_out,
        "unusually_high_valid_price": f_hi_price, "unusually_high_valid_discount": f_hi_disc,
        "zero_stock_before_transaction": f_zero_stk,
    }
    rule_counts = {k: int(v.sum()) for k, v in flags.items()}
    rule_counts["unique_duplicate_id_collisions"] = int(len(dup_ids))
    rule_counts["excluded_hard_invalid_financial"] = int(hard_bad.sum())
    rule_counts["retained_valid_financial"] = int(vm.sum())
    rule_counts["retained_valid_rating_within_financial"] = int(vr.sum())

    return {"flags": flags, "rule_counts": rule_counts, "valid_financial_mask": vm, "valid_rating_mask": vr}


def compute_metrics(raw_data, valid_mask):
    qty, price, cost, disc = raw_data[:, [5, 6, 7, 8]].T
    with np.errstate(divide="ignore", invalid="ignore"):
        gs = np.where(valid_mask, qty * price, np.nan)
        da = np.where(valid_mask, gs * disc, np.nan)
        nr = gs - da
        cg = np.where(valid_mask, qty * cost, np.nan)
        gp = nr - cg
        gm = np.where(valid_mask & (nr != 0.0) & np.isfinite(nr), gp / nr * 100.0, np.nan)
        asp = np.where(valid_mask & (qty > 0.0) & np.isfinite(qty), nr / qty, np.nan)
    return {
        "gross_sales": gs, "discount_amount": da, "net_revenue": nr, "cogs": cg,
        "gross_profit": gp, "gross_margin_pct": gm, "avg_selling_price": asp,
    }


def summarize_kpis(raw_data, metrics, audit):
    vm, vr = audit["valid_financial_mask"], audit["valid_rating_mask"]
    gs, da, nr, gp = metrics["gross_sales"][vm], metrics["discount_amount"][vm], metrics["net_revenue"][vm], metrics["gross_profit"][vm]
    qty = raw_data[vm, COL_IDX["quantity"]]
    gm = metrics["gross_margin_pct"][vm & np.isfinite(metrics["gross_margin_pct"])]
    rat = raw_data[vr, COL_IDX["customer_rating"]]
    return {
        "valid_transactions": int(vm.sum()),
        "total_units_sold": int(qty.sum()),
        "total_gross_sales_inr": round(float(gs.sum()), 2),
        "total_discount_amount_inr": round(float(da.sum()), 2),
        "total_net_revenue_inr": round(float(nr.sum()), 2),
        "total_gross_profit_inr": round(float(gp.sum()), 2),
        "aggregate_gross_margin_pct": round(float(gp.sum() / nr.sum() * 100.0), 4),
        "unweighted_mean_tx_margin_pct": round(float(gm.mean()), 4),
        "weighted_discount_pct": round(float(da.sum() / gs.sum() * 100.0), 4),
        "average_transaction_value_inr": round(float(nr.mean()), 2),
        "median_transaction_value_inr": round(float(np.median(nr)), 2),
        "mean_customer_rating_valid_fin": round(float(rat.mean()), 4),
        "valid_rating_count_valid_fin": int(rat.size),
    }


def compare_groups(raw_data, metrics, audit):
    vm, vr = audit["valid_financial_mask"], audit["valid_rating_mask"]

    def group_table(col_idx, name_map):
        col = raw_data[:, col_idx]
        rows_out = []
        for code, name in name_map.items():
            m = vm & (col == code)
            mr = vr & (col == code)
            nr_s = float(metrics["net_revenue"][m].sum())
            gp_s = float(metrics["gross_profit"][m].sum())
            units = int(raw_data[m, COL_IDX["quantity"]].sum())
            rows_out.append({
                "name": name, "transactions": int(m.sum()), "units_sold": units,
                "net_revenue_inr": round(nr_s, 2), "gross_profit_inr": round(gp_s, 2),
                "gross_margin_pct": round(gp_s / nr_s * 100.0, 2) if nr_s else 0.0,
                "mean_rating": round(float(raw_data[mr, COL_IDX["customer_rating"]].mean()), 3) if mr.any() else None,
            })
        return rows_out

    return {
        "outlets": group_table(COL_IDX["outlet_id"], OUTLET_NAMES),
        "products": group_table(COL_IDX["product_code"], PRODUCT_NAMES),
        "categories": group_table(COL_IDX["category_code"], CATEGORY_NAMES),
        "payments": group_table(COL_IDX["payment_code"], PAYMENT_NAMES),
    }


def analyze_time_trends(raw_data, metrics, audit):
    vm = audit["valid_financial_mask"]
    day_col = raw_data[:, COL_IDX["day_index"]]
    d_tx, d_u, d_nr, d_gp = np.zeros(30, int), np.zeros(30, int), np.zeros(30), np.zeros(30)
    for d in range(1, 31):
        m = vm & (day_col == d)
        d_tx[d - 1], d_u[d - 1] = int(m.sum()), int(raw_data[m, COL_IDX["quantity"]].sum())
        d_nr[d - 1], d_gp[d - 1] = metrics["net_revenue"][m].sum(), metrics["gross_profit"][m].sum()

    abs_chg = np.r_[np.nan, np.diff(d_nr)]
    pct_chg = np.r_[np.nan, np.diff(d_nr) / d_nr[:-1] * 100.0]
    cum_nr = np.cumsum(d_nr)
    ma3 = np.r_[np.full(2, np.nan), [d_nr[i - 2 : i + 1].mean() for i in range(2, 30)]]
    ma7 = np.r_[np.full(6, np.nan), [d_nr[i - 6 : i + 1].mean() for i in range(6, 30)]]
    z = (d_nr - d_nr.mean()) / d_nr.std(ddof=1)

    return [{
        "day_index": i + 1, "transactions": int(d_tx[i]), "units": int(d_u[i]),
        "net_revenue_inr": round(float(d_nr[i]), 2), "gross_profit_inr": round(float(d_gp[i]), 2),
        "abs_change_inr": None if np.isnan(abs_chg[i]) else round(float(abs_chg[i]), 2),
        "pct_change": None if np.isnan(pct_chg[i]) else round(float(pct_chg[i]), 2),
        "ma3_inr": None if np.isnan(ma3[i]) else round(float(ma3[i]), 2),
        "ma7_inr": None if np.isnan(ma7[i]) else round(float(ma7[i]), 2),
        "cumulative_net_revenue_inr": round(float(cum_nr[i]), 2), "z_score": round(float(z[i]), 3),
    } for i in range(30)]


def investigate_discounts_and_relationships(raw_data, metrics, audit):
    vm, vr = audit["valid_financial_mask"], audit["valid_rating_mask"]
    disc, qty, price = raw_data[vm, 8], raw_data[vm, 5], raw_data[vm, 6]
    nr, gp, gm = metrics["net_revenue"][vm], metrics["gross_profit"][vm], metrics["gross_margin_pct"][vm]

    labels = ["0% (No discount)", "(0%, 10%] Low", "(10%, 20%] Medium", "(20%, 25%] Standard High", ">25% Extreme (>25%)"]
    b_idx = np.select([disc == 0.0, disc <= 0.10, disc <= 0.20, disc <= 0.25, disc <= 1.0], [0, 1, 2, 3, 4], default=-1)
    bands = []
    for i, label in enumerate(labels):
        m = b_idx == i
        tx = int(m.sum())
        nr_s, gp_s = float(nr[m].sum()), float(gp[m].sum())
        bands.append({
            "band": label, "transactions": tx,
            "avg_units_per_tx": round(float(qty[m].sum() / tx), 3) if tx else 0.0,
            "gross_margin_pct": round(gp_s / nr_s * 100.0, 2) if nr_s else 0.0,
        })

    corr = {
        "discount_vs_quantity_r": round(float(np.corrcoef(disc, qty)[0, 1]), 4),
        "discount_vs_gross_margin_pct_r": round(float(np.corrcoef(disc, gm)[0, 1]), 4),
        "discount_vs_net_revenue_r": round(float(np.corrcoef(disc, nr)[0, 1]), 4),
        "unit_price_vs_quantity_r": round(float(np.corrcoef(price, qty)[0, 1]), 4),
        "discount_vs_rating_r": round(float(np.corrcoef(raw_data[vr, 8], raw_data[vr, 11])[0, 1]), 4),
        "cov_discount_vs_gross_margin_pct": round(float(np.cov(disc, gm, ddof=1)[0, 1]), 4),
    }
    return {"discount_bands": bands, "correlations": corr}


def build_anomaly_register(raw_data, metrics, audit):
    f, vm = audit["flags"], audit["valid_financial_mask"]
    nr, gp, da = metrics["net_revenue"], metrics["gross_profit"], metrics["discount_amount"]
    reg = {**f, "negative_gross_profit": vm & (gp < 0.0)}
    any_flag = np.logical_or.reduce(list(reg.values()))
    entries = []
    for r in np.flatnonzero(any_flag):
        calc = bool(vm[r])
        i_nr, i_gp, i_da = (round(float(x[r]), 2) for x in (nr, gp, da)) if calc else (None, None, None)
        entries.append({
            "row_index_0based": int(r), "transaction_id": int(raw_data[r, 0]),
            "day_index": int(raw_data[r, 1]), "outlet_id": int(raw_data[r, 2]), "product_code": int(raw_data[r, 3]),
            "reason_codes": [k.upper() for k, m in reg.items() if m[r]],
            "disposition": "RETAINED_FLAGGED_FOR_REVIEW" if calc else "EXCLUDED_FROM_FINANCIAL_SET",
            "net_revenue_inr": i_nr, "gross_profit_inr": i_gp, "discount_amount_inr": i_da,
            "priority_score": round(max(abs(i_gp), i_da, i_nr), 2) if calc else -1.0,
        })
    entries.sort(key=lambda x: (-x["priority_score"], x["row_index_0based"]))
    return entries


def run_scenarios(raw_data, metrics, audit):
    vm = audit["valid_financial_mask"]
    qty, cost, disc = raw_data[vm, 5], raw_data[vm, 7], raw_data[vm, 8]
    base_gs = metrics["gross_sales"][vm]
    base_nr, base_gp = float(metrics["net_revenue"][vm].sum()), float(metrics["gross_profit"][vm].sum())

    d_mat = np.vstack([np.clip(disc, 0.0, 0.15), np.minimum(disc, 0.25), np.full_like(disc, 0.10), np.zeros_like(disc)])
    nr_m = base_gs * (1.0 - d_mat)
    gp_m = nr_m - (qty * cost)
    labels = ["S1: Cap discount at 15% (static)", "S2: Cap discount at 25% (static)", "S3: Flat 10% discount (static)", "S4: Zero discount (static)"]

    out = [{"scenario": "Baseline (Actual)", "net_revenue_inr": round(base_nr, 2),
            "gross_profit_inr": round(base_gp, 2), "delta_gross_profit_inr": 0.0}]
    for i, lbl in enumerate(labels):
        s_nr, s_gp = float(nr_m[i].sum()), float(gp_m[i].sum())
        out.append({"scenario": lbl, "net_revenue_inr": round(s_nr, 2), "gross_profit_inr": round(s_gp, 2),
                    "delta_gross_profit_inr": round(s_gp - base_gp, 2)})
    return out


def verify_pipeline_and_hand_calculations(raw_data, metrics, audit):
    hand_checks = []
    for idx in [0, 1, 2, 6, 288]:
        q, p, c, d = raw_data[idx, [5, 6, 7, 8]].astype(float)
        nr = (q * p) * (1.0 - d)
        gp = nr - q * c
        gm = gp / nr * 100.0
        for k, v in (("gross_sales", q * p), ("discount_amount", q * p * d), ("net_revenue", nr),
                     ("cogs", q * c), ("gross_profit", gp), ("gross_margin_pct", gm), ("avg_selling_price", nr / q)):
            np.testing.assert_allclose(metrics[k][idx], v, rtol=1e-12)
        hand_checks.append({"row": idx, "transaction_id": int(raw_data[idx, 0]),
                            "hand_net_revenue": round(nr, 4), "hand_gross_profit": round(gp, 4), "hand_gross_margin_pct": round(gm, 4)})
    return {"hand_checks": hand_checks}


def export_csv_deliverables(trends, anomalies):
    def write_csv(path, cols, items):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows([["|".join(r[c]) if c == "reason_codes" else ("" if r[c] is None else r[c]) for c in cols] for r in items])

    write_csv("daily_trends.csv", (
        "day_index", "transactions", "units", "net_revenue_inr", "gross_profit_inr",
        "abs_change_inr", "pct_change", "ma3_inr", "ma7_inr", "cumulative_net_revenue_inr", "z_score",
    ), trends)
    write_csv("anomaly_register.csv", (
        "row_index_0based", "transaction_id", "day_index", "outlet_id", "product_code", "reason_codes",
        "disposition", "net_revenue_inr", "gross_profit_inr", "discount_amount_inr", "priority_score",
    ), anomalies)


def run_all(raw_data=raw, hdrs=headers, write_csv_outputs=True):
    assert tuple(hdrs) == COLUMN_NAMES and raw_data.shape == (5000, 12)
    audit = audit_and_clean(raw_data)
    metrics = compute_metrics(raw_data, audit["valid_financial_mask"])
    kpis = summarize_kpis(raw_data, metrics, audit)
    groups = compare_groups(raw_data, metrics, audit)
    trends = analyze_time_trends(raw_data, metrics, audit)
    disc = investigate_discounts_and_relationships(raw_data, metrics, audit)
    anom = build_anomaly_register(raw_data, metrics, audit)
    scen = run_scenarios(raw_data, metrics, audit)
    checks = verify_pipeline_and_hand_calculations(raw_data, metrics, audit)
    np.testing.assert_array_equal(np.nan_to_num(raw_data, nan=-9e5), np.nan_to_num(raw_snapshot, nan=-9e5))
    if write_csv_outputs:
        export_csv_deliverables(trends, anom)
    return {
        "audit_summary": {"rule_counts": audit["rule_counts"]}, "overall_kpis": kpis,
        "group_comparisons": groups, "time_trends": trends, "discount_investigation": disc,
        "anomaly_register": anom, "scenario_analysis": scen, "pipeline_checks": checks,
    }


def print_summary(res):
    kpis, rc = res["overall_kpis"], res["audit_summary"]["rule_counts"]
    g, d, s = res["group_comparisons"], res["discount_investigation"], res["scenario_analysis"]
    print(f"Valid: {rc['retained_valid_financial']}/5000 (excl={rc['excluded_hard_invalid_financial']}) | Units: {kpis['total_units_sold']}")
    print(f"Gross: INR {kpis['total_gross_sales_inr']:,.2f} | Disc: INR {kpis['total_discount_amount_inr']:,.2f} ({kpis['weighted_discount_pct']:.2f}%)")
    print(f"Net Rev: INR {kpis['total_net_revenue_inr']:,.2f} | GP: INR {kpis['total_gross_profit_inr']:,.2f} ({kpis['aggregate_gross_margin_pct']:.2f}%)")
    print(f"ATV mean/med: INR {kpis['average_transaction_value_inr']:.2f} / {kpis['median_transaction_value_inr']:.2f} | Rating: {kpis['mean_customer_rating_valid_fin']:.3f} (n={kpis['valid_rating_count_valid_fin']})")
    print("\n--- Outlets ---")
    for o in g["outlets"]:
        print(f"  {o['name']:8s} | tx={o['transactions']:4d} | units={o['units_sold']:4d} | nr=INR {o['net_revenue_inr']:10,.2f} | gp=INR {o['gross_profit_inr']:10,.2f} | gm={o['gross_margin_pct']:5.2f}%")
    print("\n--- Products ---")
    for p in g["products"]:
        print(f"  {p['name']:20s} | units={p['units_sold']:4d} | nr=INR {p['net_revenue_inr']:10,.2f} | gp=INR {p['gross_profit_inr']:10,.2f} | gm={p['gross_margin_pct']:5.2f}%")
    print("\n--- Discount Bands ---")
    for b in d["discount_bands"]:
        print(f"  {b['band']:25s} | tx={b['transactions']:4d} | avg_qty={b['avg_units_per_tx']:.3f} | gm={b['gross_margin_pct']:5.2f}%")
    print(f"  Correlations: {d['correlations']}\n\n--- Scenarios ---")
    for sc in s:
        print(f"  {sc['scenario']:34s} | nr=INR {sc['net_revenue_inr']:11,.2f} | gp=INR {sc['gross_profit_inr']:10,.2f} | d_gp=INR {sc['delta_gross_profit_inr']:+10,.2f}")
    print("\n--- Hand Checks ---")
    for h in res["pipeline_checks"]["hand_checks"]:
        print(f"  Row {h['row']:3d} (ID {h['transaction_id']}): NR={h['hand_net_revenue']:.4f}, GP={h['hand_gross_profit']:.4f}, GM={h['hand_gross_margin_pct']:.4f}% [OK]")


if __name__ == "__main__":
    print_summary(run_all())
