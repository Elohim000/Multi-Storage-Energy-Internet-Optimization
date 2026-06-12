from __future__ import annotations

import os
import pickle
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=UserWarning)


OUTPUT_DIR = Path("outputs")


def output_path(filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename


@dataclass
class OptimizerConfig:
    """集中管理模型假设，方便复现实验与灵敏性分析。"""

    scenario_path: str = str(output_path("scenarios_data.pkl"))
    h2_carbon_factor: float = 0.60
    carbon_price: float = 0.08
    h2_buy_cost: float = 0.65
    discount_rate: float = 0.08
    lifespan: int = 10
    soc_init: float = 0.5
    soc_min: float = 0.1
    soc_max: float = 0.9
    soc_terminal_weight: float = 800.0
    lpsp_limit: float = 0.01
    # LPSP 是可靠性强约束，不再依赖罚函数碰运气。
    lpsp_weight: float = 0.0
    enforce_lpsp_constraint: bool = True
    infeasible_objective_value: float = 1e9
    tracking_scale: float = 500.0
    enforce_duration_constraint: bool = True
    duration_infeasible_value: float = 1e9
    duration_min_hours: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 4.0, 0.0, 0.10, 0.005], dtype=float)
    )
    duration_max_hours: np.ndarray = field(
        default_factory=lambda: np.array([4.0, 10.0, 0.0, 1.00, 0.20], dtype=float)
    )
    throughput_cost: np.ndarray = field(
        default_factory=lambda: np.array([0.020, 0.010, 0.000, 0.005, 0.001], dtype=float)
    )
    maxiter: int = 200
    popsize: int = 10
    workers: int = -1
    seed: int = 42
    scenario_weights: Optional[Dict[str, float]] = None
    charge_eff: np.ndarray = field(
        default_factory=lambda: np.array([0.95, 0.85, 1.00, 0.90, 0.95], dtype=float)
    )
    discharge_eff: np.ndarray = field(
        default_factory=lambda: np.array([0.95, 0.85, 1.00, 0.90, 0.95], dtype=float)
    )
    self_discharge_rate_day: np.ndarray = field(
        default_factory=lambda: np.array([0.001, 0.002, 0.000, 0.050, 0.030], dtype=float)
    )
    tracking_weight: Dict[str, float] = field(
        default_factory=lambda: {
            "H2(氢能)": 0.15,
            "VRB(液流)": 0.20,
            "LFP(锂电)": 0.20,
            "FW(飞轮)": 0.10,
            "SC(电容)": 0.05,
        }
    )

    def with_updates(self, **kwargs) -> "OptimizerConfig":
        return replace(self, **kwargs)


class SmartGridOptimizer:
    """多储能容量优化与建模合理性诊断。"""

    def __init__(self, config: Optional[OptimizerConfig] = None, **kwargs):
        if config is None:
            config = OptimizerConfig()
        if kwargs:
            config = config.with_updates(**kwargs)

        self.config = config
        self.scenario_path = config.scenario_path
        self.dt = 0.25
        self.steps_per_day = 96
        self.days_per_week = 7
        self.T = self.steps_per_day * self.days_per_week

        self.names = ["LFP(锂电)", "VRB(液流)", "H2(氢能)", "FW(飞轮)", "SC(电容)"]
        self.variable_names = [
            "P_LFP(kW)",
            "E_LFP(kWh)",
            "P_VRB(kW)",
            "E_VRB(kWh)",
            "P_H2(kW)",
            "P_FW(kW)",
            "E_FW(kWh)",
            "P_SC(kW)",
            "E_SC(kWh)",
        ]

        self.cost_p = np.array([250, 700, 800, 600, 300], dtype=float)
        self.cost_e = np.array([300, 450, 0, 3000, 10000], dtype=float)
        self.cost_om = np.array([5, 10, 30, 5, 1], dtype=float)

        self.charge_eff = np.asarray(config.charge_eff, dtype=float)
        self.discharge_eff = np.asarray(config.discharge_eff, dtype=float)
        self.self_discharge_rate_day = np.asarray(config.self_discharge_rate_day, dtype=float)
        self.duration_min_hours = np.asarray(config.duration_min_hours, dtype=float)
        self.duration_max_hours = np.asarray(config.duration_max_hours, dtype=float)
        self.throughput_cost = np.asarray(config.throughput_cost, dtype=float)
        self._validate_config()
        self.self_discharge_rate_step = 1 - (1 - self.self_discharge_rate_day) ** (self.dt / 24.0)

    def _validate_config(self) -> None:
        for name, arr in [
            ("charge_eff", self.charge_eff),
            ("discharge_eff", self.discharge_eff),
            ("self_discharge_rate_day", self.self_discharge_rate_day),
            ("duration_min_hours", self.duration_min_hours),
            ("duration_max_hours", self.duration_max_hours),
            ("throughput_cost", self.throughput_cost),
        ]:
            if len(arr) != 5:
                raise ValueError(f"{name} 必须包含 5 个元素，顺序为 LFP、VRB、H2、FW、SC。")
        if np.any((self.charge_eff <= 0) | (self.charge_eff > 1)):
            raise ValueError("charge_eff 必须在 (0, 1] 范围内。")
        if np.any((self.discharge_eff <= 0) | (self.discharge_eff > 1)):
            raise ValueError("discharge_eff 必须在 (0, 1] 范围内。")
        if np.any((self.self_discharge_rate_day < 0) | (self.self_discharge_rate_day >= 1)):
            raise ValueError("self_discharge_rate_day 必须在 [0, 1) 范围内。")
        if not (0 <= self.config.soc_min < self.config.soc_init < self.config.soc_max <= 1):
            raise ValueError("SOC 约束必须满足 0 <= soc_min < soc_init < soc_max <= 1。")
        if np.any(self.duration_min_hours < 0) or np.any(self.duration_max_hours < self.duration_min_hours):
            raise ValueError("duration_min_hours/duration_max_hours 必须非负，且上限不能小于下限。")
        if np.any(self.throughput_cost < 0):
            raise ValueError("throughput_cost 必须为非负数。")

    # =========================
    # 场景与变量
    # =========================
    def load_scenarios(self) -> dict:
        if not os.path.exists(self.scenario_path):
            raise FileNotFoundError(f"未找到场景文件：{self.scenario_path}，请先运行 SceneGenerator.py。")
        with open(self.scenario_path, "rb") as f:
            scenarios_data = pickle.load(f)
        if not isinstance(scenarios_data, dict) or not scenarios_data:
            raise ValueError("scenarios_data.pkl 为空或格式错误。")

        for s_name, s_data in scenarios_data.items():
            for key in ["pv", "load", "p_bands"]:
                if key not in s_data:
                    raise ValueError(f"场景 {s_name} 缺少必要字段：{key}")
            if len(s_data["pv"]) != self.T or len(s_data["load"]) != self.T:
                raise ValueError(f"场景 {s_name} 的 pv/load 长度不是 {self.T}。")
            if len(s_data["p_bands"]) != 5:
                raise ValueError(f"场景 {s_name} 的 VMD 分量数量不是 5。")

        print(f">> 已读取场景文件：{self.scenario_path}")
        print(f">> 场景数量：{len(scenarios_data)}")
        return scenarios_data

    def get_bounds(self):
        return [
            (0, 1500), (0.1, 5000),  # LFP
            (0, 1500), (0.1, 5000),  # VRB
            (0, 1500),               # H2：只优化功率，不优化储氢容量
            (0, 1500), (0.1, 1000),  # FW
            (0, 1500), (0.1, 500),   # SC
        ]

    def unpack_x(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) != 9:
            raise ValueError("优化变量必须为 9 维：[P/E_LFP, P/E_VRB, P_H2, P/E_FW, P/E_SC]。")
        p_max = np.array([x[0], x[2], x[4], x[5], x[7]], dtype=float)
        e_max = np.array([x[1], x[3], 0.0, x[6], x[8]], dtype=float)
        return p_max, e_max

    def get_scenario_weights(self, scenarios_data: dict) -> Dict[str, float]:
        if self.config.scenario_weights is None:
            w = 1.0 / max(len(scenarios_data), 1)
            return {name: w for name in scenarios_data}
        weights = {name: float(self.config.scenario_weights.get(name, 0.0)) for name in scenarios_data}
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("scenario_weights 的总权重必须大于 0。")
        return {name: val / total for name, val in weights.items()}

    def calc_duration_hours(self, x):
        p_max, e_max = self.unpack_x(x)
        duration = np.full(len(self.names), np.nan, dtype=float)
        for i in [0, 1, 3, 4]:
            duration[i] = e_max[i] / max(p_max[i], 1e-9)
        return duration

    def duration_constraint_violation(self, x):
        if not self.config.enforce_duration_constraint:
            return 0.0
        duration = self.calc_duration_hours(x)
        violation = 0.0
        for i in [0, 1, 3, 4]:
            violation += max(0.0, self.duration_min_hours[i] - duration[i])
            violation += max(0.0, duration[i] - self.duration_max_hours[i])
        return float(violation)

    # =========================
    # 成本与物理约束
    # =========================
    def capital_recovery_factor(self) -> float:
        r = self.config.discount_rate
        n = self.config.lifespan
        return (r * (1 + r) ** n) / ((1 + r) ** n - 1)

    def calc_costs(self, x) -> dict:
        p_max, e_max = self.unpack_x(x)
        crf = self.capital_recovery_factor()
        capex_by_storage = (p_max * self.cost_p + e_max * self.cost_e) * crf / 365
        opex_by_storage = (p_max * self.cost_om) / 365
        return {
            "capex_day": float(np.sum(capex_by_storage)),
            "opex_day": float(np.sum(opex_by_storage)),
            "capex_by_storage": capex_by_storage,
            "opex_by_storage": opex_by_storage,
        }

    def calc_throughput_cost_day(self, dispatch_result) -> float:
        cost = 0.0
        for i, name in enumerate(self.names):
            throughput = np.sum(np.abs(dispatch_result["hist"][name])) * self.dt
            cost += throughput * self.throughput_cost[i] / self.days_per_week
        return float(cost)

    def _apply_self_discharge(self, e_curr, e_max):
        loss = np.zeros_like(e_curr, dtype=float)
        for i in [0, 1, 3, 4]:
            before = e_curr[i]
            soc_min_energy = e_max[i] * self.config.soc_min
            available_above_min = max(before - soc_min_energy, 0.0)
            step_loss = available_above_min * self.self_discharge_rate_step[i]
            e_curr[i] = max(before - step_loss, 0.0)
            loss[i] = max(step_loss, 0.0)
        return loss

    def _bat_phys(self, req, i, p_max, e_max, e_curr):
        charge_eff = self.charge_eff[i]
        discharge_eff = self.discharge_eff[i]
        soc_min = e_max[i] * self.config.soc_min
        soc_max = e_max[i] * self.config.soc_max

        if req > 0:
            available_energy = max(e_curr[i] - soc_min, 0.0)
            p_limit = available_energy * discharge_eff / self.dt
            p = min(req, p_max[i], p_limit)
            p = max(p, 0.0)
            e_curr[i] -= (p * self.dt) / discharge_eff
        else:
            available_room = max(soc_max - e_curr[i], 0.0)
            p_limit = available_room / (charge_eff * self.dt)
            p = max(req, -p_max[i], -p_limit)
            p = min(p, 0.0)
            e_curr[i] += abs(p) * self.dt * charge_eff

        e_curr[i] = min(max(e_curr[i], soc_min), soc_max)
        return p

    # =========================
    # EMS 调度与惩罚
    # =========================
    def ems_dispatch(self, x, p_bands, load_curve=None):
        p_max, e_max_raw = self.unpack_x(x)
        e_max = e_max_raw.copy()
        e_max[2] = 1e9  # H2 等效为外购氢燃料供能，不建储氢 SOC。
        e_curr = e_max * self.config.soc_init

        hist = {name: np.zeros(self.T) for name in self.names}
        loss_energy_total = 0.0
        curtailment_energy_total = 0.0
        daily_loss_energy = np.zeros(self.days_per_week)
        daily_curtailment_energy = np.zeros(self.days_per_week)
        self_discharge_loss = np.zeros(len(self.names), dtype=float)

        band_map = {2: 0, 1: 1, 0: 2, 3: 3, 4: 4}
        order = [2, 1, 0, 3, 4]

        for t in range(self.T):
            self_discharge_loss += self._apply_self_discharge(e_curr, e_max)
            rem = 0.0
            for storage_idx in order:
                target = np.asarray(p_bands[band_map[storage_idx]], dtype=float)[t] + rem
                if storage_idx == 2:
                    h2_req = max(0.0, target)
                    p_h2 = min(h2_req, p_max[2])
                    hist["H2(氢能)"][t] = p_h2
                    rem = target - p_h2
                else:
                    act = self._bat_phys(target, storage_idx, p_max, e_max, e_curr)
                    hist[self.names[storage_idx]][t] = act
                    rem = target - act

            unmet_power = max(0.0, rem)
            curtailment_power = max(0.0, -rem)
            loss_energy_total += unmet_power * self.dt
            curtailment_energy_total += curtailment_power * self.dt
            daily_loss_energy[t // self.steps_per_day] += unmet_power * self.dt
            daily_curtailment_energy[t // self.steps_per_day] += curtailment_power * self.dt

        final_soc = e_curr / e_max
        final_soc[2] = np.nan
        h2_energy = float(np.sum(hist["H2(氢能)"]) * self.dt)
        h2_carbon_emission = h2_energy * self.config.h2_carbon_factor
        h2_carbon_cost_day = h2_carbon_emission * self.config.carbon_price / self.days_per_week

        daily_lpsp = []
        weekly_avg_lpsp = 0.0
        if load_curve is not None:
            load_curve = np.asarray(load_curve, dtype=float)
            for d in range(self.days_per_week):
                start = d * self.steps_per_day
                end = (d + 1) * self.steps_per_day
                load_energy = np.sum(load_curve[start:end]) * self.dt
                daily_lpsp.append(daily_loss_energy[d] / load_energy if load_energy > 0 else 0.0)
            weekly_avg_lpsp = float(np.mean(daily_lpsp))

        return {
            "hist": hist,
            "loss_energy_total": float(loss_energy_total),
            "curtailment_energy_total": float(curtailment_energy_total),
            "daily_loss_energy": daily_loss_energy,
            "daily_curtailment_energy": daily_curtailment_energy,
            "final_soc": final_soc,
            "h2_energy": h2_energy,
            "h2_carbon_emission": float(h2_carbon_emission),
            "h2_carbon_cost_day": float(h2_carbon_cost_day),
            "self_discharge_loss": self_discharge_loss,
            "daily_lpsp": daily_lpsp,
            "weekly_avg_lpsp": weekly_avg_lpsp,
        }

    def calc_soc_penalty(self, final_soc):
        soc_indices = [0, 1, 3, 4]
        soc = np.asarray(final_soc, dtype=float)[soc_indices]
        terminal = self.config.soc_terminal_weight * float(np.sum((soc - self.config.soc_init) ** 2))
        return terminal, terminal

    def calc_lpsp_penalty(self, weekly_avg_lpsp):
        if self.config.enforce_lpsp_constraint:
            return 0.0
        excess = max(0.0, weekly_avg_lpsp - self.config.lpsp_limit)
        return self.config.lpsp_weight * excess ** 2

    def calc_band_tracking_penalty(self, hist, p_bands):
        band_map = {2: 0, 1: 1, 0: 2, 3: 3, 4: 4}
        penalty_by_storage = {}
        ratio_by_storage = {}
        total = 0.0

        for storage_idx, band_idx in band_map.items():
            storage_name = self.names[storage_idx]
            target = np.asarray(p_bands[band_idx], dtype=float).copy()
            actual = np.asarray(hist[storage_name], dtype=float)
            if storage_idx == 2:
                target = np.maximum(target, 0.0)

            deviation_energy = np.sum(np.abs(target - actual)) * self.dt
            target_energy = np.sum(np.abs(target)) * self.dt
            ratio = deviation_energy / max(target_energy, 1e-6)
            weight = self.config.tracking_weight.get(storage_name, 0.0)
            penalty = self.config.tracking_scale * weight * ratio
            penalty_by_storage[storage_name] = float(penalty)
            ratio_by_storage[storage_name] = float(ratio)
            total += penalty

        return float(total), penalty_by_storage, ratio_by_storage

    def calc_penalty_breakdown(self, dispatch_result, p_bands):
        soc_total, soc_terminal = self.calc_soc_penalty(dispatch_result["final_soc"])
        lpsp_penalty = self.calc_lpsp_penalty(dispatch_result["weekly_avg_lpsp"])
        tracking_total, tracking_by_storage, tracking_ratio = self.calc_band_tracking_penalty(
            dispatch_result["hist"], p_bands
        )
        total = soc_total + lpsp_penalty + tracking_total
        return {
            "SOC周期偏离惩罚": soc_terminal,
            "LPSP软约束惩罚": lpsp_penalty,
            "分频跟踪惩罚": tracking_total,
            "软约束惩罚合计": total,
            "失电量指标(kWh，不计入目标)": dispatch_result["loss_energy_total"],
            "跟踪惩罚_分项": tracking_by_storage,
            "跟踪误差率_分项": tracking_ratio,
        }

    def calc_dispatch_diagnostics(self, x, dispatch_result):
        p_max, _ = self.unpack_x(x)
        rows = []
        for i, name in enumerate(self.names):
            power = np.asarray(dispatch_result["hist"][name], dtype=float)
            denom = max(p_max[i], 1e-9)
            rows.append({
                "储能类型": name,
                "额定功率(kW)": p_max[i],
                "平均功率(kW)": float(np.mean(power)),
                "平均绝对功率(kW)": float(np.mean(np.abs(power))),
                "最大功率利用率": float(np.max(np.abs(power)) / denom),
                "饱和率(>=99%额定功率)": float(np.mean(np.abs(power) >= 0.99 * denom)) if p_max[i] > 0 else 0.0,
                "能量吞吐量(kWh)": float(np.sum(np.abs(power)) * self.dt),
                "日均吞吐退化成本(元/天)": float(np.sum(np.abs(power)) * self.dt * self.throughput_cost[i] / self.days_per_week),
                "终点SOC": float(dispatch_result["final_soc"][i]) if i != 2 else np.nan,
            })
        return rows

    def calc_vmd_diagnostics(self, scenarios_data):
        rows = []
        for s_name, s_data in scenarios_data.items():
            bands = [np.asarray(b, dtype=float) for b in s_data["p_bands"]]
            p_net = np.asarray(s_data["load"], dtype=float) - np.asarray(s_data["pv"], dtype=float)
            recon = np.sum(np.vstack(bands), axis=0)
            total_abs_energy = sum(np.sum(np.abs(b)) * self.dt for b in bands)
            row = {
                "场景": s_name,
                "VMD_RMSE": float(np.sqrt(np.mean((p_net - recon) ** 2))),
                "VMD_MAE": float(np.mean(np.abs(p_net - recon))),
            }
            for idx, band in enumerate(bands, start=1):
                energy = np.sum(np.abs(band)) * self.dt
                row[f"频段{idx}_绝对能量(kWh)"] = float(energy)
                row[f"频段{idx}_能量占比"] = float(energy / max(total_abs_energy, 1e-6))
                row[f"频段{idx}_最大绝对功率(kW)"] = float(np.max(np.abs(band)))
            rows.append(row)
        return pd.DataFrame(rows)

    # =========================
    # 目标函数与优化
    # =========================
    def objective(self, x, scenarios_data):
        duration_violation = self.duration_constraint_violation(x)
        if duration_violation > 0:
            return self.config.duration_infeasible_value * (1.0 + duration_violation)

        costs = self.calc_costs(x)
        scenario_weights = self.get_scenario_weights(scenarios_data)

        weighted_h2_buy_cost = 0.0
        weighted_h2_carbon_cost = 0.0
        weighted_throughput_cost = 0.0
        weighted_penalty = 0.0
        max_lpsp_violation = 0.0

        for s_name, s_data in scenarios_data.items():
            weight = scenario_weights[s_name]
            dispatch = self.ems_dispatch(x, s_data["p_bands"], s_data["load"])
            max_lpsp_violation = max(
                max_lpsp_violation,
                dispatch["weekly_avg_lpsp"] - self.config.lpsp_limit,
            )
            h2_buy_cost_day = dispatch["h2_energy"] * self.config.h2_buy_cost / self.days_per_week
            penalty = self.calc_penalty_breakdown(dispatch, s_data["p_bands"])["软约束惩罚合计"]
            weighted_h2_buy_cost += weight * h2_buy_cost_day
            weighted_h2_carbon_cost += weight * dispatch["h2_carbon_cost_day"]
            weighted_throughput_cost += weight * self.calc_throughput_cost_day(dispatch)
            weighted_penalty += weight * penalty

        if self.config.enforce_lpsp_constraint and max_lpsp_violation > 0:
            return self.config.infeasible_objective_value * (1.0 + max_lpsp_violation)

        return (
            costs["capex_day"]
            + costs["opex_day"]
            + weighted_h2_buy_cost
            + weighted_h2_carbon_cost
            + weighted_throughput_cost
            + weighted_penalty
        )

    def lpsp_constraint_values(self, x, scenarios_data):
        """每个场景均需满足 lpsp_limit - weekly_avg_lpsp >= 0。"""
        values = []
        for _, s_data in scenarios_data.items():
            dispatch = self.ems_dispatch(x, s_data["p_bands"], s_data["load"])
            values.append(self.config.lpsp_limit - dispatch["weekly_avg_lpsp"])
        return np.asarray(values, dtype=float)

    def optimize(self, scenarios_data, maxiter=None, popsize=None, workers=None):
        return differential_evolution(
            self.objective,
            self.get_bounds(),
            args=(scenarios_data,),
            maxiter=self.config.maxiter if maxiter is None else maxiter,
            popsize=self.config.popsize if popsize is None else popsize,
            workers=self.config.workers if workers is None else workers,
            updating="deferred",
            seed=self.config.seed,
            polish=True,
        )

    # =========================
    # 绘图
    # =========================
    def plot_dispatch_results(self, best_x, scenarios_data, output_png=output_path("聚类极端周仿真结果.png")):
        fig, axes = plt.subplots(len(scenarios_data), 1, figsize=(14, 4 * len(scenarios_data)), sharex=True)
        if len(scenarios_data) == 1:
            axes = [axes]
        cmap = plt.get_cmap("tab10")

        for i, (s_name, s_data) in enumerate(scenarios_data.items()):
            dispatch = self.ems_dispatch(best_x, s_data["p_bands"], s_data["load"])
            ax = axes[i]
            ax.plot(s_data["load"], label="负载", color="black", linewidth=1.4)
            ax.plot(s_data["pv"], label="光伏", color="orange", linewidth=1.2)
            for j, name in enumerate(self.names):
                ax.plot(dispatch["hist"][name], label=name, linewidth=0.9, color=cmap(j))
            ax.set_title(f"{s_name} 调度仿真（周平均LPSP: {dispatch['weekly_avg_lpsp'] * 100:.4f}%）")
            ax.set_ylabel("功率(kW)")
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right", ncol=4, fontsize="small")

        axes[-1].set_xlabel("时间步长 (15min)")
        plt.tight_layout()
        plt.savefig(output_png, dpi=600, bbox_inches="tight")
        plt.close(fig)
        print(f">> 整周调度图已保存至: {output_png}")

    def plot_penalty_comparison(self, penalty_df, output_png=output_path("惩罚项构成对比.png")):
        plot_df = penalty_df[penalty_df["场景"] != "综合/平均"].copy()
        cols = ["SOC周期偏离惩罚", "LPSP软约束惩罚", "分频跟踪惩罚"]
        fig, ax = plt.subplots(figsize=(12, 5))
        bottom = np.zeros(len(plot_df))
        for col in cols:
            ax.bar(plot_df["场景"], plot_df[col], bottom=bottom, label=col)
            bottom += plot_df[col].to_numpy(dtype=float)
        ax.set_ylabel("软约束惩罚")
        ax.set_title("各场景软约束惩罚构成")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize="small")
        plt.tight_layout()
        plt.savefig(output_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f">> 惩罚项构成图已保存至: {output_png}")

    # =========================
    # 主流程与输出
    # =========================
    def run_and_report(self):
        scenarios_data = self.load_scenarios()
        print(">> 正在执行差分进化寻优...")
        print(f">> 优化变量维度: {len(self.variable_names)}（H2 不再优化容量）")
        print(f">> 自放电率(日): {self.self_discharge_rate_day.tolist()}")

        res = self.optimize(scenarios_data)
        best_x = res.x
        costs = self.calc_costs(best_x)
        weights = self.get_scenario_weights(scenarios_data)

        all_scene_data = []
        scene_summary = []
        penalty_summary = []
        diagnostic_rows = []

        weighted_h2_buy = 0.0
        weighted_h2_carbon = 0.0
        weighted_throughput_cost = 0.0
        weighted_penalty = 0.0

        print("\n" + "=" * 86)
        print(f"{'最优配置结果报告（建模合理性修正版）':^86}")
        print("-" * 86)
        print(f"DE目标函数值: {res.fun:.4f}")
        print("-" * 86)

        p_max, e_max = self.unpack_x(best_x)
        for i, name in enumerate(self.names):
            if i == 2:
                print(f"{name:<12} | 额定功率: {p_max[i]:>10.2f} kW | 储氢容量: 不建模（外购氢燃料等效）")
            else:
                print(f"{name:<12} | 额定功率: {p_max[i]:>10.2f} kW | 额定容量: {e_max[i]:>10.2f} kWh")

        for s_name, s_data in scenarios_data.items():
            dispatch = self.ems_dispatch(best_x, s_data["p_bands"], s_data["load"])
            penalty = self.calc_penalty_breakdown(dispatch, s_data["p_bands"])
            h2_buy_cost_day = dispatch["h2_energy"] * self.config.h2_buy_cost / self.days_per_week
            weight = weights[s_name]
            weighted_h2_buy += weight * h2_buy_cost_day
            weighted_h2_carbon += weight * dispatch["h2_carbon_cost_day"]
            throughput_cost_day = self.calc_throughput_cost_day(dispatch)
            weighted_throughput_cost += weight * throughput_cost_day
            weighted_penalty += weight * penalty["软约束惩罚合计"]

            meta = s_data.get("meta", {})
            final_soc = dispatch["final_soc"]
            weekly_lpsp_percent = dispatch["weekly_avg_lpsp"] * 100

            print(f"\n[{s_name}] 权重={weight:.4f}")
            print(
                f"场景信息 -> {meta.get('场景类型', '')} | {meta.get('季节', '')} | "
                f"{meta.get('开始时间', '')} ~ {meta.get('结束时间', '')}"
            )
            print(
                "终点 SOC -> "
                + " | ".join([f"{self.names[j]}: {final_soc[j]:.4f}" for j in [0, 1, 3, 4]])
            )
            print(f"周平均LPSP: {weekly_lpsp_percent:.4f}%")
            print(f"氢能周发电量: {dispatch['h2_energy']:.2f} kWh")
            print(f"失电量: {dispatch['loss_energy_total']:.4f} kWh")
            print(f"弃光量: {dispatch['curtailment_energy_total']:.4f} kWh")
            print(f"软约束惩罚合计: {penalty['软约束惩罚合计']:.4f}")

            scene_summary.append({
                "场景": s_name,
                "场景权重": weight,
                "场景类型": meta.get("场景类型", ""),
                "季节": meta.get("季节", ""),
                "开始时间": meta.get("开始时间", ""),
                "结束时间": meta.get("结束时间", ""),
                "氢能周发电量(kWh)": dispatch["h2_energy"],
                "氢燃料日均买氢成本(元/天)": h2_buy_cost_day,
                "氢燃料周碳排放量(kgCO2)": dispatch["h2_carbon_emission"],
                "氢燃料日均碳排成本(元/天)": dispatch["h2_carbon_cost_day"],
                "日均吞吐退化成本(元/天)": throughput_cost_day,
                "失电量(kWh)": dispatch["loss_energy_total"],
                "弃光量(kWh)": dispatch["curtailment_energy_total"],
                "自放电损耗合计(kWh)": float(np.sum(dispatch["self_discharge_loss"])),
                "LFP自放电损耗(kWh)": float(dispatch["self_discharge_loss"][0]),
                "VRB自放电损耗(kWh)": float(dispatch["self_discharge_loss"][1]),
                "FW自放电损耗(kWh)": float(dispatch["self_discharge_loss"][3]),
                "SC自放电损耗(kWh)": float(dispatch["self_discharge_loss"][4]),
                "周平均LPSP(%)": weekly_lpsp_percent,
                "VMD_RMSE": meta.get("VMD_RMSE", np.nan),
                "VMD_MAE": meta.get("VMD_MAE", np.nan),
            })

            penalty_summary.append({
                "场景": s_name,
                "场景权重": weight,
                "SOC周期偏离惩罚": penalty["SOC周期偏离惩罚"],
                "LPSP软约束惩罚": penalty["LPSP软约束惩罚"],
                "分频跟踪惩罚": penalty["分频跟踪惩罚"],
                "软约束惩罚合计": penalty["软约束惩罚合计"],
                "失电量指标(kWh，不计入目标)": penalty["失电量指标(kWh，不计入目标)"],
                "弃光量指标(kWh，不计入目标)": dispatch["curtailment_energy_total"],
            })

            diagnostic_rows.extend([
                {"场景": s_name, **row} for row in self.calc_dispatch_diagnostics(best_x, dispatch)
            ])

            df_scene = pd.DataFrame({
                "场景": s_name,
                "时刻": np.arange(self.T),
                "周内第几天": np.repeat(np.arange(1, self.days_per_week + 1), self.steps_per_day),
                "日内时刻": np.tile(np.arange(self.steps_per_day), self.days_per_week),
                "负载(kW)": s_data["load"],
                "光伏(kW)": s_data["pv"],
            })
            for name in self.names:
                df_scene[f"{name}_功率(kW)"] = dispatch["hist"][name]
            df_scene["周平均LPSP(%)"] = weekly_lpsp_percent
            df_scene["场景弃光量(kWh)"] = dispatch["curtailment_energy_total"]
            df_scene["场景权重"] = weight
            all_scene_data.append(df_scene)

        real_cost_day = (
            costs["capex_day"]
            + costs["opex_day"]
            + weighted_h2_buy
            + weighted_h2_carbon
            + weighted_throughput_cost
        )
        total_objective = real_cost_day + weighted_penalty

        print("-" * 86)
        print(f"日均固定投资成本      : {costs['capex_day']:.2f} 元/天")
        print(f"日均运维成本          : {costs['opex_day']:.2f} 元/天")
        print(f"加权平均买氢成本      : {weighted_h2_buy:.2f} 元/天")
        print(f"加权平均氢碳排成本    : {weighted_h2_carbon:.2f} 元/天")
        print(f"加权平均吞吐退化成本  : {weighted_throughput_cost:.2f} 元/天")
        print(f"系统日均实际经济成本  : {real_cost_day:.2f} 元/天")
        print(f"加权平均软约束惩罚    : {weighted_penalty:.2f}")
        print(f"目标函数合计          : {total_objective:.2f}")
        print("=" * 86)

        detail_path = output_path("仿真结果明细_含氢碳排.xlsx")
        summary_path = output_path("场景汇总结果_含氢碳排.xlsx")
        penalty_path = output_path("惩罚项成本统计_含氢碳排.xlsx")
        diagnostic_path = output_path("建模诊断汇总.xlsx")

        pd.concat(all_scene_data, ignore_index=True).to_excel(detail_path, index=False)

        summary_df = pd.DataFrame(scene_summary)
        summary_df.loc[len(summary_df)] = self._weighted_summary_row(summary_df, weights)
        summary_df.to_excel(summary_path, index=False)

        penalty_df = pd.DataFrame(penalty_summary)
        penalty_avg = {"场景": "综合/平均", "场景权重": 1.0}
        for col in penalty_df.columns:
            if col not in ["场景", "场景权重"]:
                penalty_avg[col] = float(np.sum(penalty_df[col] * penalty_df["场景权重"]))
        penalty_df.loc[len(penalty_df)] = penalty_avg
        penalty_df.to_excel(penalty_path, index=False)

        self._write_capacity_and_diagnostics(
            best_x,
            scenarios_data,
            diagnostic_rows,
            costs,
            real_cost_day,
            weighted_penalty,
            diagnostic_path=diagnostic_path,
        )
        self.plot_dispatch_results(best_x, scenarios_data)
        self.plot_penalty_comparison(penalty_df)

        print(f"\n>> 详细仿真数据已保存至: {detail_path}")
        print(f">> 场景汇总结果已保存至: {summary_path}")
        print(f">> 惩罚项统计已保存至: {penalty_path}")
        print(f">> 建模诊断汇总已保存至: {diagnostic_path}")
        return res, best_x, scenarios_data

    def _weighted_summary_row(self, summary_df, weights):
        row = {
            "场景": "综合/平均",
            "场景权重": 1.0,
            "场景类型": "加权统计汇总",
            "季节": "",
            "开始时间": "",
            "结束时间": "",
        }
        for col in summary_df.columns:
            if col in row or col in ["场景", "场景类型", "季节", "开始时间", "结束时间"]:
                continue
            if pd.api.types.is_numeric_dtype(summary_df[col]):
                row[col] = float(np.sum(summary_df[col] * summary_df["场景"].map(weights)))
        return row

    def _write_capacity_and_diagnostics(
        self,
        best_x,
        scenarios_data,
        diagnostic_rows,
        costs,
        real_cost_day,
        weighted_penalty,
        diagnostic_path=output_path("建模诊断汇总.xlsx"),
    ):
        p_max, e_max = self.unpack_x(best_x)
        duration = self.calc_duration_hours(best_x)
        total_capex = max(float(np.sum(costs["capex_by_storage"])), 1e-9)
        cap_rows = []
        for i, name in enumerate(self.names):
            cap_rows.append({
                "储能类型": name,
                "额定功率(kW)": p_max[i],
                "额定容量(kWh)": np.nan if i == 2 else e_max[i],
                "持续时间E/P(h)": np.nan if i == 2 else duration[i],
                "持续时间下限(h)": np.nan if i == 2 else self.duration_min_hours[i],
                "持续时间上限(h)": np.nan if i == 2 else self.duration_max_hours[i],
                "功率成本(元/kW)": self.cost_p[i],
                "容量成本(元/kWh)": self.cost_e[i],
                "吞吐退化成本(元/kWh)": self.throughput_cost[i],
                "日均投资成本(元/天)": costs["capex_by_storage"][i],
                "日均运维成本(元/天)": costs["opex_by_storage"][i],
                "投资成本占比": costs["capex_by_storage"][i] / total_capex,
            })

        model_rows = [
            {"检查项": "优化变量", "结论": "H2 只保留功率变量，不优化储氢容量。"},
            {"检查项": "SOC约束", "结论": f"过程 SOC 使用硬约束 [{self.config.soc_min:.2f}, {self.config.soc_max:.2f}]，终点仅保留周期偏离软目标。"},
            {"检查项": "持续时间约束", "结论": "LFP、VRB、FW、SC 使用 E/P 持续时间硬约束，避免出现不符合物理直觉的功率/容量组合。"},
            {"检查项": "可靠性", "结论": "LPSP为主可靠性指标，失电量仅输出诊断，不重复计入目标。"},
            {"检查项": "弃光统计", "结论": "弃光量作为诊断指标输出，当前不计入目标函数。"},
            {"检查项": "循环退化", "结论": f"按吞吐量计入日均退化成本，系数为 {self.throughput_cost.tolist()} 元/kWh。"},
            {"检查项": "自放电", "结论": f"采用默认日自放电率 {self.self_discharge_rate_day.tolist()}。"},
            {"检查项": "负荷模型", "结论": "当前为理想矩形负荷，用于容量配置实验；平滑负荷属于后续扩展。"},
            {"检查项": "成本口径", "结论": f"实际经济成本={real_cost_day:.2f} 元/天，软约束惩罚={weighted_penalty:.2f}。"},
        ]

        with pd.ExcelWriter(diagnostic_path) as writer:
            pd.DataFrame(cap_rows).to_excel(writer, sheet_name="容量与成本", index=False)
            pd.DataFrame(diagnostic_rows).to_excel(writer, sheet_name="调度诊断", index=False)
            self.calc_vmd_diagnostics(scenarios_data).to_excel(writer, sheet_name="VMD诊断", index=False)
            pd.DataFrame(model_rows).to_excel(writer, sheet_name="建模检查说明", index=False)


if __name__ == "__main__":
    optimizer = SmartGridOptimizer()
    optimizer.run_and_report()
