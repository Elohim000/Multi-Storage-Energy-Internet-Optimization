from __future__ import annotations

import argparse
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from SmartGridOptimizer import OptimizerConfig, SmartGridOptimizer, output_path


def build_oat_cases():
    """基准参数扰动法：用于解释惩罚系数合理性和模型稳健性。"""
    return [
        {
            "组合编号": "Base",
            "说明": "基准参数",
            "soc_terminal_weight": 800.0,
            "tracking_scale": 500.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "SOC-L",
            "说明": "SOC周期惩罚减半",
            "soc_terminal_weight": 400.0,
            "tracking_scale": 500.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "SOC-H",
            "说明": "SOC周期惩罚加倍",
            "soc_terminal_weight": 1600.0,
            "tracking_scale": 500.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "TRK-L",
            "说明": "分频跟踪权重减半",
            "soc_terminal_weight": 800.0,
            "tracking_scale": 250.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "TRK-H",
            "说明": "分频跟踪权重加倍",
            "soc_terminal_weight": 800.0,
            "tracking_scale": 1000.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "SD-H",
            "说明": "自放电率提高50%",
            "soc_terminal_weight": 800.0,
            "tracking_scale": 500.0,
            "self_discharge_scale": 1.5,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "CYC-H",
            "说明": "循环退化成本提高50%",
            "soc_terminal_weight": 800.0,
            "tracking_scale": 500.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.5,
        },
        {
            "组合编号": "LOW-LOW",
            "说明": "SOC惩罚与跟踪权重同时偏低",
            "soc_terminal_weight": 400.0,
            "tracking_scale": 250.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
        {
            "组合编号": "HIGH-HIGH",
            "说明": "SOC惩罚与跟踪权重同时偏高",
            "soc_terminal_weight": 1600.0,
            "tracking_scale": 1000.0,
            "self_discharge_scale": 1.0,
            "cycle_cost_scale": 1.0,
        },
    ]


def build_config(case, maxiter, popsize, workers):
    base_self_discharge = np.array([0.001, 0.002, 0.000, 0.050, 0.030], dtype=float)
    base_throughput_cost = np.array([0.020, 0.010, 0.000, 0.005, 0.001], dtype=float)

    self_discharge = base_self_discharge * case["self_discharge_scale"]
    self_discharge[2] = 0.0
    throughput_cost = base_throughput_cost * case["cycle_cost_scale"]
    throughput_cost[2] = 0.0

    return OptimizerConfig(
        soc_terminal_weight=case["soc_terminal_weight"],
        tracking_scale=case["tracking_scale"],
        self_discharge_rate_day=self_discharge,
        throughput_cost=throughput_cost,
        maxiter=maxiter,
        popsize=popsize,
        workers=workers,
    )


def evaluate_solution(optimizer, scenarios_data, x):
    costs = optimizer.calc_costs(x)
    weights = optimizer.get_scenario_weights(scenarios_data)
    p_max, e_max = optimizer.unpack_x(x)
    duration = optimizer.calc_duration_hours(x)

    weighted_h2_buy = 0.0
    weighted_h2_carbon = 0.0
    weighted_throughput_cost = 0.0
    weighted_penalty = 0.0
    weighted_lpsp = 0.0
    max_lpsp = 0.0
    weighted_loss = 0.0
    weighted_curtailment = 0.0
    weighted_h2_energy = 0.0
    weighted_soc_deviation = 0.0
    weighted_tracking_penalty = 0.0

    weighted_soc = np.zeros(5, dtype=float)
    weighted_power_util = np.zeros(5, dtype=float)

    for s_name, s_data in scenarios_data.items():
        weight = weights[s_name]
        dispatch = optimizer.ems_dispatch(x, s_data["p_bands"], s_data["load"])
        penalty = optimizer.calc_penalty_breakdown(dispatch, s_data["p_bands"])
        h2_buy_cost_day = dispatch["h2_energy"] * optimizer.config.h2_buy_cost / optimizer.days_per_week

        weighted_h2_buy += weight * h2_buy_cost_day
        weighted_h2_carbon += weight * dispatch["h2_carbon_cost_day"]
        weighted_throughput_cost += weight * optimizer.calc_throughput_cost_day(dispatch)
        weighted_penalty += weight * penalty["软约束惩罚合计"]
        weighted_tracking_penalty += weight * penalty["分频跟踪惩罚"]
        weighted_lpsp += weight * dispatch["weekly_avg_lpsp"]
        max_lpsp = max(max_lpsp, dispatch["weekly_avg_lpsp"])
        weighted_loss += weight * dispatch["loss_energy_total"]
        weighted_curtailment += weight * dispatch["curtailment_energy_total"]
        weighted_h2_energy += weight * dispatch["h2_energy"]

        soc_vals = dispatch["final_soc"][[0, 1, 3, 4]]
        weighted_soc_deviation += weight * float(np.mean(np.abs(soc_vals - optimizer.config.soc_init)))

        diag = optimizer.calc_dispatch_diagnostics(x, dispatch)
        for i, item in enumerate(diag):
            weighted_power_util[i] += weight * item["最大功率利用率"]
            if i != 2:
                weighted_soc[i] += weight * item["终点SOC"]

    real_cost = (
        costs["capex_day"]
        + costs["opex_day"]
        + weighted_h2_buy
        + weighted_h2_carbon
        + weighted_throughput_cost
    )

    return {
        "实际日均经济成本(元/天)": real_cost,
        "日均投资成本(元/天)": costs["capex_day"],
        "日均运维成本(元/天)": costs["opex_day"],
        "日均买氢成本(元/天)": weighted_h2_buy,
        "日均氢碳排成本(元/天)": weighted_h2_carbon,
        "日均吞吐退化成本(元/天)": weighted_throughput_cost,
        "软约束惩罚": weighted_penalty,
        "分频跟踪惩罚": weighted_tracking_penalty,
        "目标函数值": real_cost + weighted_penalty,
        "加权周平均LPSP(%)": weighted_lpsp * 100,
        "最大场景LPSP(%)": max_lpsp * 100,
        "加权失电量(kWh)": weighted_loss,
        "加权弃光量(kWh)": weighted_curtailment,
        "加权氢能周发电量(kWh)": weighted_h2_energy,
        "平均终点SOC偏离": weighted_soc_deviation,
        "P_LFP(kW)": p_max[0],
        "E_LFP(kWh)": e_max[0],
        "P_VRB(kW)": p_max[1],
        "E_VRB(kWh)": e_max[1],
        "P_H2(kW)": p_max[2],
        "P_FW(kW)": p_max[3],
        "E_FW(kWh)": e_max[3],
        "P_SC(kW)": p_max[4],
        "E_SC(kWh)": e_max[4],
        "LFP_E/P(h)": duration[0],
        "VRB_E/P(h)": duration[1],
        "FW_E/P(h)": duration[3],
        "SC_E/P(h)": duration[4],
        "LFP终点SOC": weighted_soc[0],
        "VRB终点SOC": weighted_soc[1],
        "FW终点SOC": weighted_soc[3],
        "SC终点SOC": weighted_soc[4],
        "LFP最大功率利用率": weighted_power_util[0],
        "VRB最大功率利用率": weighted_power_util[1],
        "H2最大功率利用率": weighted_power_util[2],
        "FW最大功率利用率": weighted_power_util[3],
        "SC最大功率利用率": weighted_power_util[4],
    }


def run_oat_sensitivity(maxiter=30, popsize=4, workers=-1):
    cases = build_oat_cases()
    base_optimizer = SmartGridOptimizer(OptimizerConfig(maxiter=maxiter, popsize=popsize, workers=workers))
    scenarios_data = base_optimizer.load_scenarios()

    rows = []
    print(f">> 开始基准参数扰动灵敏度分析，共 {len(cases)} 组...")
    for case in cases:
        config = build_config(case, maxiter=maxiter, popsize=popsize, workers=workers)
        optimizer = SmartGridOptimizer(config)
        res = optimizer.optimize(scenarios_data, maxiter=maxiter, popsize=popsize, workers=workers)
        metrics = evaluate_solution(optimizer, scenarios_data, res.x)
        row = {
            "组合编号": case["组合编号"],
            "说明": case["说明"],
            "soc_terminal_weight": case["soc_terminal_weight"],
            "tracking_scale": case["tracking_scale"],
            "self_discharge_scale": case["self_discharge_scale"],
            "cycle_cost_scale": case["cycle_cost_scale"],
            **metrics,
        }
        rows.append(row)
        print(
            f">> {case['组合编号']} 完成：目标={metrics['目标函数值']:.2f}, "
            f"最大LPSP={metrics['最大场景LPSP(%)']:.3f}%"
        )

    result_df = pd.DataFrame(rows)
    result_path = output_path("灵敏性分析结果.xlsx")
    summary_path = output_path("灵敏性分析汇总.xlsx")
    figure_path = output_path("灵敏性分析对比图.png")

    result_df.to_excel(result_path, index=False)
    write_summary(result_df, summary_path)
    plot_sensitivity(result_df, figure_path)
    print(f">> 灵敏性分析结果已保存至: {result_path}")
    print(f">> 灵敏性分析汇总已保存至: {summary_path}")
    return result_df


def write_summary(result_df, summary_path):
    base = result_df[result_df["组合编号"] == "Base"].iloc[0]
    metrics = [
        "实际日均经济成本(元/天)",
        "软约束惩罚",
        "目标函数值",
        "最大场景LPSP(%)",
        "平均终点SOC偏离",
        "分频跟踪惩罚",
        "加权弃光量(kWh)",
    ]

    rows = []
    for _, row in result_df.iterrows():
        if row["组合编号"] == "Base":
            continue
        item = {"组合编号": row["组合编号"], "说明": row["说明"]}
        for metric in metrics:
            base_val = base[metric]
            item[f"{metric}_变化量"] = row[metric] - base_val
            item[f"{metric}_变化率"] = (row[metric] - base_val) / base_val if abs(base_val) > 1e-9 else np.nan
        rows.append(item)

    summary_df = pd.DataFrame(rows)
    with pd.ExcelWriter(summary_path) as writer:
        result_df.to_excel(writer, sheet_name="原始结果", index=False)
        summary_df.to_excel(writer, sheet_name="相对基准变化", index=False)


def plot_sensitivity(result_df, figure_path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    labels = result_df["组合编号"]
    plot_items = [
        ("实际日均经济成本(元/天)", "经济成本"),
        ("软约束惩罚", "软约束惩罚"),
        ("最大场景LPSP(%)", "最大场景LPSP"),
        ("平均终点SOC偏离", "终点SOC平均偏离"),
    ]
    for ax, (col, title) in zip(axes.ravel(), plot_items):
        ax.bar(labels, result_df[col])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="能源互联网实验基准参数扰动灵敏度分析")
    parser.add_argument("--maxiter", type=int, default=30, help="每组差分进化迭代数")
    parser.add_argument("--popsize", type=int, default=4, help="每组差分进化种群规模")
    parser.add_argument("--workers", type=int, default=-1, help="并行进程数，默认使用全部核心")
    args = parser.parse_args()
    run_oat_sensitivity(maxiter=args.maxiter, popsize=args.popsize, workers=args.workers)


if __name__ == "__main__":
    main()
