import os
import warnings
import pickle
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from vmdpy import VMD


OUTPUT_DIR = Path("outputs")


def output_path(filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore', category=UserWarning)


class SceneGenerator:
    def __init__(self, file_path):
        self.file_path = file_path
        self.dt = 0.25  # 15min
        self.steps_per_day = 96
        self.days_per_week = 7
        self.T = self.steps_per_day * self.days_per_week  # 672
        self.names = ['LFP(锂电)', 'VRB(液流)', 'H2(氢能)', 'FW(飞轮)', 'SC(电容)']

        # 成本参数 (元/kW, 元/kWh, 元/kW/年, 寿命)
        self.cost_p = np.array([250, 700, 800, 600, 300], dtype=float)
        self.cost_e = np.array([300, 450, 0, 3000, 10000], dtype=float)
        self.cost_om = np.array([5, 10, 30, 5, 1], dtype=float)
        self.lifespan = 10  # 统一折旧年限

        # 效率：当前仍按原模型设为1.0，后续第3项改进时再加入充放电效率、自放电
        self.eff = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
        self.soc_init = 0.5

        # 氢燃料电池买氢成本 (元/kWh)
        self.h2_buy_cost = 0.65

        # 四季负载顶端值（kW）
        self.season_load_peak = {
            '春季': 120.0,
            '夏季': 140.0,
            '秋季': 120.0,
            '冬季': 135.0
        }

        # 聚类相关参数
        self.corr_low = 0.2
        self.corr_high = 0.8
        self.random_state = 42

    # =========================
    # 1. 数据读取与列名识别
    # =========================
    def _read_input_file(self):
        """自动读取 xlsx/csv"""
        if self.file_path.lower().endswith('.csv'):
            df = pd.read_csv(self.file_path)
        else:
            df = pd.read_excel(self.file_path)
        return df

    def _find_pv_column(self, df):
        """自动识别光伏出力列"""
        candidates = [
            'fact_power', 'pv_power', 'PV_power', 'pv', 'PV', '光伏出力', '光伏功率', '功率'
        ]
        for col in candidates:
            if col in df.columns:
                return col

        for col in df.columns:
            col_str = str(col).lower()
            if ('fact' in col_str and 'power' in col_str) or ('pv' in col_str) or ('光伏' in str(col)):
                return col

        raise ValueError(f"未找到光伏功率列，请检查 Data 文件列名。当前列名为: {list(df.columns)}")

    def _find_time_column(self, df):
        """自动识别时间列"""
        candidates = [
            'time', 'Time', 'datetime', 'Datetime', 'date', 'Date', '接收时间',
            '日期', '时间', '时刻', 'timestamp', 'Timestamp'
        ]
        for col in candidates:
            if col in df.columns:
                return col

        for col in df.columns:
            col_str = str(col).lower()
            if ('time' in col_str) or ('date' in col_str) or ('日期' in str(col)) or ('时间' in str(col)):
                return col

        raise ValueError(f"未找到时间列，无法构造周场景。当前列名为: {list(df.columns)}")

    def _find_weather_columns(self, df, pv_col, time_col, exclude_cumulative=True):
        """
        自动识别气象变量列。
        默认排除“日累积”列，避免累积量对聚类造成冗余干扰。
        """
        preferred = [
            '总辐射', '直接辐射', '散射辐射', '斜面辐射',
            '环境温度', '气压', '湿度', '背板温度', '风速', '风向', '日照小时数'
        ]

        cols = []
        for col in preferred:
            if col in df.columns and col not in [pv_col, time_col]:
                cols.append(col)

        # 如果不是标准列名，则兜底选择其他数值列
        for col in df.columns:
            if col in cols or col in [pv_col, time_col]:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            if exclude_cumulative and ('日累积' in str(col)):
                continue
            if col in ['month', 'date_only', 'day_idx', 'season']:
                continue
            cols.append(col)

        # 去除全空或常数列
        valid_cols = []
        for col in cols:
            s = pd.to_numeric(df[col], errors='coerce')
            if s.notna().sum() > 0 and s.nunique(dropna=True) > 1:
                valid_cols.append(col)

        return valid_cols

    def _prepare_dataframe(self):
        """读取并整理原始数据"""
        df = self._read_input_file().copy()
        pv_col = self._find_pv_column(df)
        time_col = self._find_time_column(df)

        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        if df[time_col].isna().all():
            raise ValueError(f"时间列 {time_col} 无法解析为 datetime，请检查格式。")

        df[pv_col] = pd.to_numeric(df[pv_col], errors='coerce')
        df = df.dropna(subset=[time_col, pv_col]).copy()
        df = df.sort_values(time_col).reset_index(drop=True)

        # 气象列转数值，无法转的保留为NaN
        for col in df.columns:
            if col != time_col and col != pv_col:
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], errors='coerce')

        df['month'] = df[time_col].dt.month
        df['date_only'] = df[time_col].dt.date
        df['season'] = df['month'].apply(self._month_to_season)

        return df, pv_col, time_col

    def _month_to_season(self, month):
        """月份映射到季节"""
        if month in [2, 3, 4]:
            return '春季'
        elif month in [5, 6, 7]:
            return '夏季'
        elif month in [8, 9, 10]:
            return '秋季'
        else:
            return '冬季'

    # =========================
    # 2. 负载曲线
    # =========================
    def get_daily_load(self, season_name):
        """根据季节生成当天理想负载"""
        peak_load = self.season_load_peak[season_name]
        load = np.zeros(self.steps_per_day)
        load[20:24] = np.linspace(0, peak_load, 4)
        load[24:72] = peak_load
        load[72:76] = np.linspace(peak_load, 0, 4)
        return load

    def get_weekly_load(self, season_name):
        """典型周负载：一周内每天负载形状相同"""
        return np.concatenate([self.get_daily_load(season_name) for _ in range(self.days_per_week)])

    # =========================
    # 3. 场景构建：相关性筛选 + 聚类代表周 + 极端周
    # =========================
    def analyze_pv_weather_correlation(self, df, pv_col, weather_cols, use_daytime=False):
        """
        光伏出力与气象变量相关性分析。
        默认使用全天数据；如果use_daytime=True，只使用光伏出力>0的样本。
        """
        if len(weather_cols) == 0:
            print(">> 未检测到可用气象列，跳过相关性分析。")
            return [], pd.DataFrame(columns=['气象变量', '相关系数', '绝对相关系数', '是否选入聚类'])

        data = df[[pv_col] + weather_cols].copy()
        if use_daytime:
            data = data[data[pv_col] > 0].copy()

        corr = data.corr(numeric_only=True)[pv_col].drop(pv_col)
        corr_df = pd.DataFrame({
            '气象变量': corr.index,
            '相关系数': corr.values,
            '绝对相关系数': np.abs(corr.values)
        })
        corr_df['是否选入聚类'] = corr_df['绝对相关系数'].between(self.corr_low, self.corr_high)
        corr_df = corr_df.sort_values('绝对相关系数', ascending=False).reset_index(drop=True)

        selected_weather_cols = corr_df.loc[corr_df['是否选入聚类'], '气象变量'].tolist()

        corr_df.to_excel(output_path('光伏气象相关性分析.xlsx'), index=False)

        plt.figure(figsize=(10, 5))
        plt.bar(corr_df['气象变量'], corr_df['相关系数'])
        plt.axhline(self.corr_low, linestyle='--', linewidth=1)
        plt.axhline(-self.corr_low, linestyle='--', linewidth=1)
        plt.axhline(self.corr_high, linestyle=':', linewidth=1)
        plt.axhline(-self.corr_high, linestyle=':', linewidth=1)
        plt.title('光伏出力与气象变量相关性分析')
        plt.ylabel('Pearson相关系数')
        plt.xticks(rotation=45, ha='right')
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(output_path('光伏气象相关性分析.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print(">> 光伏-气象相关性分析完成。")
        print(">> 选入聚类的气象变量:", selected_weather_cols if selected_weather_cols else '无，仅使用光伏特征聚类')
        return selected_weather_cols, corr_df

    def _is_complete_day(self, day_df, time_col):
        """判断某一天是否为完整96点15分钟数据"""
        if len(day_df) != self.steps_per_day:
            return False
        t = day_df[time_col].sort_values().reset_index(drop=True)
        diffs = t.diff().dropna()
        if len(diffs) == 0:
            return False
        # 允许极少数时间戳格式问题，但主要间隔应为15分钟
        return (diffs == pd.Timedelta(minutes=15)).mean() >= 0.95

    def _build_all_complete_weeks_with_weather(self, df, pv_col, time_col, selected_weather_cols):
        """
        从全年数据中构造非重叠完整周。
        每个完整周包含pv曲线、气象数据、起止日期和季节信息。
        """
        day_map = {}
        for date_value, day_df in df.groupby('date_only'):
            day_df = day_df.sort_values(time_col).copy()
            if self._is_complete_day(day_df, time_col):
                day_map[pd.Timestamp(date_value)] = day_df

        dates = sorted(day_map.keys())
        weekly_data = []
        i = 0
        week_id = 0

        while i + self.days_per_week <= len(dates):
            candidate_dates = dates[i:i + self.days_per_week]
            is_consecutive = all(
                candidate_dates[j] == candidate_dates[j - 1] + pd.Timedelta(days=1)
                for j in range(1, self.days_per_week)
            )

            if is_consecutive:
                week_df = pd.concat([day_map[d] for d in candidate_dates], ignore_index=True)
                if len(week_df) == self.T:
                    start_time = week_df[time_col].iloc[0]
                    end_time = week_df[time_col].iloc[-1]
                    month_mode = int(week_df['month'].mode().iloc[0])
                    season_name = self._month_to_season(month_mode)

                    pv_curve = week_df[pv_col].to_numpy(dtype=float)
                    weather_matrix = week_df[selected_weather_cols].copy() if selected_weather_cols else pd.DataFrame(index=week_df.index)

                    weekly_data.append({
                        'week_id': week_id,
                        'start_time': start_time,
                        'end_time': end_time,
                        'start_date': start_time.date(),
                        'end_date': end_time.date(),
                        'season': season_name,
                        'pv': pv_curve,
                        'weather': weather_matrix,
                        'week_df': week_df
                    })
                    week_id += 1
                i += self.days_per_week
            else:
                i += 1

        if len(weekly_data) == 0:
            raise ValueError('未能从数据中构造任何完整周，请检查时间连续性和采样间隔。')

        season_count = pd.Series([w['season'] for w in weekly_data]).value_counts().to_dict()
        print(f">> 全年共构造完整周数量: {len(weekly_data)}")
        print(f">> 完整周季节分布: {season_count}")
        return weekly_data

    def _build_week_feature_table(self, weekly_data, selected_weather_cols):
        """为每个完整周构造聚类特征"""
        rows = []

        for w in weekly_data:
            pv = np.nan_to_num(w['pv'].astype(float), nan=0.0)
            daily_energy = []
            for d in range(self.days_per_week):
                pv_day = pv[d * self.steps_per_day:(d + 1) * self.steps_per_day]
                daily_energy.append(np.sum(pv_day) * self.dt)
            daily_energy = np.array(daily_energy, dtype=float)

            ramp = np.diff(pv)
            row = {
                'week_id': w['week_id'],
                '开始时间': w['start_time'],
                '结束时间': w['end_time'],
                '季节': w['season'],
                '周总发电量(kWh)': np.sum(pv) * self.dt,
                '光伏平均出力(kW)': np.mean(pv),
                '光伏最大出力(kW)': np.max(pv),
                '光伏标准差(kW)': np.std(pv),
                '光伏峰谷差(kW)': np.max(pv) - np.min(pv),
                '日均发电量(kWh)': np.mean(daily_energy),
                '日发电量标准差(kWh)': np.std(daily_energy),
                '非零出力小时数(h)': np.sum(pv > 1e-6) * self.dt,
                '最大爬坡幅度(kW/15min)': np.max(np.abs(ramp)) if len(ramp) > 0 else 0.0,
                '平均绝对爬坡(kW/15min)': np.mean(np.abs(ramp)) if len(ramp) > 0 else 0.0,
            }

            for col in selected_weather_cols:
                s = pd.to_numeric(w['weather'][col], errors='coerce')
                row[f'{col}_均值'] = s.mean()
                row[f'{col}_最大值'] = s.max()
                row[f'{col}_最小值'] = s.min()
                row[f'{col}_标准差'] = s.std()

            rows.append(row)

        feature_df = pd.DataFrame(rows)
        feature_df.to_excel(output_path('聚类周特征表.xlsx'), index=False)
        return feature_df

    def _select_best_cluster_k_by_silhouette(self, X_scaled, k_min=2, k_max=6, force_k=None):
        """用轮廓系数选择聚类数；force_k不为None时固定使用指定K"""
        n_samples = X_scaled.shape[0]
        if n_samples < 3:
            raise ValueError('完整周样本数过少，无法进行KMeans聚类。')

        valid_k_max = min(k_max, n_samples - 1)
        scores = []
        models = {}

        for k in range(k_min, valid_k_max + 1):
            model = KMeans(n_clusters=k, random_state=self.random_state, n_init=20)
            labels = model.fit_predict(X_scaled)
            # 轮廓系数要求至少2类且不能每个样本一类
            score = silhouette_score(X_scaled, labels)
            scores.append({'聚类数K': k, '轮廓系数': score})
            models[k] = (model, labels)

        score_df = pd.DataFrame(scores)
        score_df.to_excel(output_path('聚类轮廓系数评分.xlsx'), index=False)

        plt.figure(figsize=(7, 4))
        plt.plot(score_df['聚类数K'], score_df['轮廓系数'], marker='o')
        plt.title('不同聚类数的轮廓系数评分')
        plt.xlabel('聚类数 K')
        plt.ylabel('轮廓系数')
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_path('聚类轮廓系数曲线.png'), dpi=300, bbox_inches='tight')
        plt.close()

        if force_k is not None:
            if force_k not in models:
                raise ValueError(f'force_k={force_k} 不合法。当前样本数下可选K范围为 {k_min}~{valid_k_max}。')
            best_k = force_k
        else:
            best_k = int(score_df.loc[score_df['轮廓系数'].idxmax(), '聚类数K'])

        best_model, best_labels = models[best_k]
        print(">> 聚类轮廓系数评分:")
        print(score_df.to_string(index=False))
        print(f">> 最终采用聚类数 K={best_k}" + ("（按老师建议固定）" if force_k is not None else "（轮廓系数最优）"))
        return best_k, best_model, best_labels, score_df

    def _select_representative_weeks_by_cluster(self, weekly_data, feature_df, X_scaled, labels, cluster_model):
        """每个聚类选择距离中心最近的真实周作为代表周"""
        scenarios = {}
        meta_rows = []
        selected_week_ids = set()

        for cluster_id in range(cluster_model.n_clusters):
            idxs = np.where(labels == cluster_id)[0]
            center = cluster_model.cluster_centers_[cluster_id]
            distances = np.linalg.norm(X_scaled[idxs] - center, axis=1)
            selected_pos = int(idxs[np.argmin(distances)])
            w = weekly_data[selected_pos]
            selected_week_ids.add(w['week_id'])

            scenario_name = f'聚类场景{cluster_id + 1}'
            scenarios[scenario_name] = {
                'pv': w['pv'].copy(),
                'load': self.get_weekly_load(w['season']),
                'meta': {
                    'week_id': w['week_id'],
                    '场景类型': '聚类代表周',
                    '聚类编号': cluster_id + 1,
                    '开始时间': w['start_time'],
                    '结束时间': w['end_time'],
                    '季节': w['season'],
                    '周总发电量(kWh)': float(feature_df.loc[selected_pos, '周总发电量(kWh)']),
                    '平均绝对爬坡(kW/15min)': float(feature_df.loc[selected_pos, '平均绝对爬坡(kW/15min)'])
                }
            }
            meta_rows.append({'场景名称': scenario_name, **scenarios[scenario_name]['meta']})

        return scenarios, meta_rows, selected_week_ids

    def _select_extreme_weeks(self, weekly_data, feature_df, already_selected_week_ids):
        """补充极端低光伏、高光伏、高波动周；与聚类代表周重复则跳过"""
        scenarios = {}
        meta_rows = []

        extreme_specs = [
            ('极端低光伏周', '周总发电量(kWh)', 'min'),
            ('极端高光伏周', '周总发电量(kWh)', 'max'),
            ('极端高波动周', '平均绝对爬坡(kW/15min)', 'max'),
        ]

        used_ids = set(already_selected_week_ids)
        for scenario_name, col, mode in extreme_specs:
            sorted_df = feature_df.sort_values(col, ascending=(mode == 'min')).reset_index(drop=False)

            selected_row = None
            for _, row in sorted_df.iterrows():
                week_id = int(row['week_id'])
                if week_id not in used_ids:
                    selected_row = row
                    break

            if selected_row is None:
                print(f">> 警告：{scenario_name} 与已有聚类代表周全部重复，未额外加入。")
                continue

            week_id = int(selected_row['week_id'])
            selected_pos = int(selected_row['index'])
            w = weekly_data[selected_pos]
            used_ids.add(week_id)

            scenarios[scenario_name] = {
                'pv': w['pv'].copy(),
                'load': self.get_weekly_load(w['season']),
                'meta': {
                    'week_id': week_id,
                    '场景类型': '极端情况周',
                    '聚类编号': np.nan,
                    '开始时间': w['start_time'],
                    '结束时间': w['end_time'],
                    '季节': w['season'],
                    '周总发电量(kWh)': float(selected_row['周总发电量(kWh)']),
                    '平均绝对爬坡(kW/15min)': float(selected_row['平均绝对爬坡(kW/15min)'])
                }
            }
            meta_rows.append({'场景名称': scenario_name, **scenarios[scenario_name]['meta']})

        return scenarios, meta_rows

    def _get_vmd_bands(self, p_net, K=5, alpha=2000, tau=0, DC=0, init=1, tol=1e-7):
        """对净负荷进行VMD分解，并返回K个模态"""
        pad_len = self.steps_per_day
        p_net = np.asarray(p_net, dtype=float)
        p_net_padded = np.concatenate([p_net[-pad_len:], p_net, p_net[:pad_len]])

        u_padded, _, _ = VMD(
            p_net_padded,
            alpha=alpha,
            tau=tau,
            K=K,
            DC=DC,
            init=init,
            tol=tol
        )
        return [u_padded[j, pad_len:-pad_len] for j in range(K)]

    def get_cluster_extreme_scenarios_with_vmd(self, force_k=4, use_daytime_corr=False):
        """
        新版场景生成：
        1) 读取光伏和气象数据；
        2) 做光伏-气象相关性分析，筛选abs(corr)在0.2~0.8之间的气象变量；
        3) 构造全年完整周样本；
        4) 提取周级光伏+气象特征；
        5) KMeans聚类，并用轮廓系数评分；
        6) 选取每类中心最近真实周作为代表周；
        7) 补充极端低光伏、高光伏、高波动周；
        8) 对每个场景执行VMD分解。
        """
        df, pv_col, time_col = self._prepare_dataframe()
        weather_cols = self._find_weather_columns(df, pv_col, time_col, exclude_cumulative=True)

        print(">> 正在执行：气象相关性筛选 + 聚类代表周 + 极端周 + VMD分解...")
        print(f">> 时间列: {time_col} | 光伏列: {pv_col}")
        print(f">> 初始气象候选列: {weather_cols}")

        selected_weather_cols, corr_df = self.analyze_pv_weather_correlation(
            df, pv_col, weather_cols, use_daytime=use_daytime_corr
        )

        weekly_data = self._build_all_complete_weeks_with_weather(
            df, pv_col, time_col, selected_weather_cols
        )
        feature_df = self._build_week_feature_table(weekly_data, selected_weather_cols)

        feature_cols = [
            c for c in feature_df.columns
            if c not in ['week_id', '开始时间', '结束时间', '季节']
        ]
        X = feature_df[feature_cols].copy()
        X = X.fillna(X.mean(numeric_only=True))

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        best_k, cluster_model, labels, score_df = self._select_best_cluster_k_by_silhouette(
            X_scaled, k_min=2, k_max=6, force_k=force_k
        )
        feature_df['聚类编号'] = labels + 1
        feature_df.to_excel(output_path('聚类周特征表.xlsx'), index=False)

        cluster_scenarios, cluster_meta_rows, selected_week_ids = self._select_representative_weeks_by_cluster(
            weekly_data, feature_df, X_scaled, labels, cluster_model
        )
        extreme_scenarios, extreme_meta_rows = self._select_extreme_weeks(
            weekly_data, feature_df, selected_week_ids
        )

        scenarios_data = {}
        scenarios_data.update(cluster_scenarios)
        scenarios_data.update(extreme_scenarios)

        # 对每个场景执行VMD
        for scenario_name, s_data in scenarios_data.items():
            p_net = s_data['load'] - s_data['pv']
            s_data['p_bands'] = self._get_vmd_bands(p_net, K=5)

            # 重构误差统计，便于检查VMD分解质量
            reconstructed = np.sum(np.vstack(s_data['p_bands']), axis=0)
            err = p_net - reconstructed
            s_data['meta']['VMD_RMSE'] = float(np.sqrt(np.mean(err ** 2)))
            s_data['meta']['VMD_MAE'] = float(np.mean(np.abs(err)))

        meta_df = pd.DataFrame(cluster_meta_rows + extreme_meta_rows)
        if not meta_df.empty:
            meta_df.to_excel(output_path('聚类与极端周场景信息.xlsx'), index=False)

        print(">> 新场景生成完成，场景列表:")
        for name, s_data in scenarios_data.items():
            m = s_data['meta']
            print(
                f"   - {name}: {m['场景类型']} | {m['季节']} | "
                f"{m['开始时间']} ~ {m['结束时间']} | "
                f"周发电量={m['周总发电量(kWh)']:.2f} kWh | "
                f"VMD_RMSE={m['VMD_RMSE']:.6f}"
            )

        if len(scenarios_data) == 0:
            raise ValueError('未成功生成任何聚类或极端周场景。')

        return scenarios_data

    # =========================
    # 兼容旧方法：四季平均典型周
    # =========================
    def _build_complete_weeks_in_season(self, df, pv_col, season_name):
        season_df = df[df['season'] == season_name].copy().reset_index(drop=True)
        if len(season_df) < self.T:
            return []

        # 旧版兼容逻辑：按完整日和连续7日构周
        day_map = {}
        time_col = self._find_time_column(df)
        for date_value, day_df in season_df.groupby('date_only'):
            day_df = day_df.sort_values(time_col).copy()
            if self._is_complete_day(day_df, time_col):
                day_map[pd.Timestamp(date_value)] = day_df

        dates = sorted(day_map.keys())
        weeks = []
        i = 0
        while i + self.days_per_week <= len(dates):
            candidate_dates = dates[i:i + self.days_per_week]
            is_consecutive = all(
                candidate_dates[j] == candidate_dates[j - 1] + pd.Timedelta(days=1)
                for j in range(1, self.days_per_week)
            )
            if is_consecutive:
                week_df = pd.concat([day_map[d] for d in candidate_dates], ignore_index=True)
                if len(week_df) == self.T:
                    weeks.append(week_df[pv_col].to_numpy(dtype=float))
                i += self.days_per_week
            else:
                i += 1
        print(f"{season_name} 提取到完整周数量: {len(weeks)}")
        return weeks

    def _get_typical_week_by_average(self, weekly_curves):
        week_matrix = np.vstack(weekly_curves)
        return np.mean(week_matrix, axis=0)

    def get_scenarios_with_vmd(self):
        """旧版：按季节平均典型周生成场景，保留用于对比。"""
        df, pv_col, time_col = self._prepare_dataframe()
        scenarios_data = {}
        season_names = ['春季', '夏季', '秋季', '冬季']

        print(">> 正在按季节平均典型周并执行VMD频域分解（旧版方法）...")
        for season_name in season_names:
            weekly_curves = self._build_complete_weeks_in_season(df, pv_col, season_name)
            if len(weekly_curves) == 0:
                print(f">> 警告：{season_name} 无足够完整数据构造典型周，已跳过。")
                continue

            pv_curve = self._get_typical_week_by_average(weekly_curves)
            load_curve = self.get_weekly_load(season_name)
            p_net = load_curve - pv_curve
            scenarios_data[season_name] = {
                'pv': pv_curve,
                'load': load_curve,
                'p_bands': self._get_vmd_bands(p_net, K=5),
                'meta': {'场景类型': '四季平均典型周', '季节': season_name}
            }

        if len(scenarios_data) == 0:
            raise ValueError('未成功生成任何季节典型周场景。')
        return scenarios_data

    # =========================
    # 4. 绘图辅助
    # =========================
    def plot_cluster_extreme_pv(self, scenarios_data):
        """绘制聚类代表周与极端周光伏曲线"""
        plt.figure(figsize=(14, 6))
        cmap = plt.get_cmap('tab10')

        for i, (scenario_name, s_data) in enumerate(scenarios_data.items()):
            meta = s_data.get('meta', {})
            label = f"{scenario_name}({meta.get('季节', '')})"
            plt.plot(s_data['pv'], label=label, linewidth=1.3, color=cmap(i % 10))

        for d in range(1, self.days_per_week):
            plt.axvline(d * self.steps_per_day, color='gray', linestyle='--', alpha=0.25)

        plt.title('聚类代表周与极端周光伏出力曲线')
        plt.xlabel('时间步长 (15min)')
        plt.ylabel('光伏出力 (kW)')
        plt.legend(loc='upper right', ncol=2, fontsize='small')
        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(output_path('聚类代表周与极端周光伏曲线.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_typical_week_pv(self, scenarios_data):
        """兼容旧函数名：绘制当前scenarios_data中的光伏曲线"""
        self.plot_cluster_extreme_pv(scenarios_data)

    def select_representative_day(self, pv_week):
        """从一周中选择日发电量最接近周平均日发电量的一天"""
        daily_energy = []
        for d in range(self.days_per_week):
            pv_day = pv_week[d * self.steps_per_day:(d + 1) * self.steps_per_day]
            daily_energy.append(np.sum(pv_day) * self.dt)
        daily_energy = np.array(daily_energy)
        return int(np.argmin(np.abs(daily_energy - np.mean(daily_energy))))

    def plot_daily_vmd_decomposition(self, scenarios_data, season_name=None, day_idx=None):
        """
        绘制某个场景中的某一天净负荷VMD分解。
        参数season_name沿用旧名称，实际可传任意场景名，如'聚类场景1'。
        """
        if season_name is None:
            season_name = next(iter(scenarios_data.keys()))

        if season_name not in scenarios_data:
            print(f">> 警告：未找到{season_name}场景，无法绘制VMD分解图。")
            return

        s_data = scenarios_data[season_name]
        if day_idx is None:
            day_idx = self.select_representative_day(s_data['pv'])
        if day_idx < 0 or day_idx >= self.days_per_week:
            raise ValueError('day_idx必须在0到6之间。')

        start = day_idx * self.steps_per_day
        end = (day_idx + 1) * self.steps_per_day
        pv_day = s_data['pv'][start:end]
        load_day = s_data['load'][start:end]
        p_net_day = load_day - pv_day

        u_day = np.vstack(self._get_vmd_bands(p_net_day, K=5))
        x_axis = np.arange(self.steps_per_day)

        fig, axes = plt.subplots(6, 1, figsize=(14, 12), sharex=True)
        axes[0].plot(x_axis, p_net_day, linewidth=1.8, label='原始净负荷')
        axes[0].set_title(f"{season_name} 第{day_idx + 1}天净负荷及VMD分解结果")
        axes[0].set_ylabel('功率(kW)')
        axes[0].legend(loc='upper right', fontsize='small')
        axes[0].grid(alpha=0.2)

        mode_names = [
            'IMF1 / 低频分量',
            'IMF2 / 中低频分量',
            'IMF3 / 中频分量',
            'IMF4 / 高频分量',
            'IMF5 / 超高频分量'
        ]

        for i in range(5):
            axes[i + 1].plot(x_axis, u_day[i], linewidth=1.5, label=mode_names[i])
            axes[i + 1].set_ylabel('功率(kW)')
            axes[i + 1].legend(loc='upper right', fontsize='small')
            axes[i + 1].grid(alpha=0.2)

        axes[-1].set_xlabel('时间步长 (15min)')
        plt.tight_layout()
        safe_name = str(season_name).replace('/', '_').replace('\\', '_')
        plt.savefig(output_path(f'{safe_name}_第{day_idx + 1}天VMD分解结果.png'), dpi=300, bbox_inches='tight')
        plt.show()

    # =========================
    # 5. 场景生成结果保存与读取
    # =========================
    def save_scenarios(self, scenarios_data, output_path=output_path('scenarios_data.pkl')):
        """将场景数据保存为pkl，供优化调度模块直接读取。"""
        with open(output_path, 'wb') as f:
            pickle.dump(scenarios_data, f)
        print(f">> 场景数据已保存至: {output_path}")
        return output_path

    def generate_and_save(self, output_path=output_path('scenarios_data.pkl'), use_cluster_extreme=True, force_k=4, use_daytime_corr=False):
        """
        一键生成场景并保存。
        默认使用：气象相关性筛选 + 聚类代表周 + 极端情况周 + VMD分解。
        """
        if use_cluster_extreme:
            scenarios_data = self.get_cluster_extreme_scenarios_with_vmd(
                force_k=force_k,
                use_daytime_corr=use_daytime_corr
            )
        else:
            scenarios_data = self.get_scenarios_with_vmd()

        first_scenario = next(iter(scenarios_data.keys()))
        self.plot_daily_vmd_decomposition(scenarios_data, season_name=first_scenario, day_idx=None)
        self.plot_cluster_extreme_pv(scenarios_data)
        self.save_scenarios(scenarios_data, output_path=output_path)
        return scenarios_data

    @staticmethod
    def load_scenarios(input_path=output_path('scenarios_data.pkl')):
        """读取已保存的场景数据。"""
        with open(input_path, 'rb') as f:
            return pickle.load(f)


if __name__ == '__main__':
    generator = SceneGenerator('Data.xlsx')
    # force_k=4：按老师建议固定4类；如果想完全按轮廓系数自动选K，可改为 force_k=None
    generator.generate_and_save(output_path=output_path('scenarios_data.pkl'), use_cluster_extreme=True, force_k=4)
