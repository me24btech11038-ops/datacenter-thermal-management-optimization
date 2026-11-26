import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Ensure output directory exists
os.makedirs("results", exist_ok=True)


class ServerRackThermalModel:
    """
    2-Node Lumped-Capacitance Thermal Model for a High-Density Data Center Rack.
    Models heat transfer from IT Server Hardware -> Rack Containment Air -> CRAC Cooling Unit.
    """

    def __init__(self, c_server=45000.0, c_air=12000.0, r_conv=0.0045):
        self.C_s = c_server      # Thermal capacitance of server hardware [J/K]
        self.C_a = c_air         # Thermal capacitance of rack air volume [J/K]
        self.R_conv = r_conv     # Convective thermal resistance (server-to-air) [K/W]
        self.rho_air = 1.2       # Air density [kg/m^3]
        self.cp_air = 1005.0     # Specific heat of air [J/(kg*K)]

    def dynamic_it_load(self, t):
        """Simulates a 24-hour diurnal workload profile (in Watts)."""
        base_load = 12000.0      # 12 kW baseline
        peak_var = 6000.0        # +6 kW daytime computational surge
        # Sinusoidal load peaking at t = 14 hours (50,400 seconds)
        return base_load + peak_var * np.sin(np.pi * ((t / 3600.0) % 24) / 24.0) ** 2

    def fan_power(self, flow_rate_m3s):
        """Affinity laws: Fan power scales cubically with volumetric flow rate."""
        nominal_flow = 1.5       # m^3/s
        nominal_power = 1800.0   # W
        return nominal_power * (flow_rate_m3s / nominal_flow) ** 3

    def odes(self, t, y, flow_rate_m3s, t_supply):
        T_server, T_air = y
        Q_it = self.dynamic_it_load(t)

        # Heat transfer from server hardware to local air
        Q_conv = (T_server - T_air) / self.R_conv

        # Heat removed by CRAC supply air
        m_dot = self.rho_air * flow_rate_m3s
        Q_cool = m_dot * self.cp_air * (T_air - t_supply)

        dTs_dt = (Q_it - Q_conv) / self.C_s
        dTa_dt = (Q_conv - Q_cool) / self.C_a
        return [dTs_dt, dTa_dt]

    def simulate(self, flow_rate_m3s=1.2, t_supply=18.0, hours=24):
        t_span = (0, hours * 3600)
        t_eval = np.linspace(0, hours * 3600, 500)
        y0 = [t_supply + 15.0, t_supply + 2.0]

        sol = solve_ivp(
            self.odes,
            t_span,
            y0,
            args=(flow_rate_m3s, t_supply),
            t_eval=t_eval,
            method="RK45",
        )

        q_it_profile = np.array([self.dynamic_it_load(t) for t in sol.t])
        p_fan = self.fan_power(flow_rate_m3s)
        # Partial PUE = (IT Power + Cooling Fan Power) / IT Power
        p_pue = (np.mean(q_it_profile) + p_fan) / np.mean(q_it_profile)

        return {
            "time_hr": sol.t / 3600.0,
            "T_server": sol.y[0],
            "T_air": sol.y[1],
            "Q_it_kW": q_it_profile / 1000.0,
            "max_T_server": np.max(sol.y[0]),
            "fan_power_W": p_fan,
            "pPUE": p_pue,
        }


def run_parametric_and_ml_study():
    model = ServerRackThermalModel()

    # 1. Baseline vs. Optimized Transient Simulation
    res_high_flow = model.simulate(flow_rate_m3s=1.6, t_supply=18.0)
    res_eco_flow = model.simulate(flow_rate_m3s=1.05, t_supply=20.0)

    plt.figure(figsize=(10, 5))
    plt.plot(res_high_flow["time_hr"], res_high_flow["T_server"], label="Over-provisioned (1.6 m³/s, 18°C Supply)", lw=2)
    plt.plot(res_eco_flow["time_hr"], res_eco_flow["T_server"], label="Optimized Eco-Mode (1.05 m³/s, 20°C Supply)", lw=2, linestyle="--")
    plt.axhline(85.0, color="red", linestyle=":", label="ASHRAE Thermal Throttle Limit (85°C)")
    plt.title("24-Hour Server Component Transient Temperature Response")
    plt.xlabel("Time (Hours)")
    plt.ylabel("Server Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/transient_thermal_response.png", dpi=300)
    plt.close()

    # 2. Generate Synthetic Experimental Dataset for ML Surrogate Modeling
    np.random.seed(42)
    n_samples = 250
    flows = np.random.uniform(0.6, 2.0, n_samples)
    t_supplies = np.random.uniform(15.0, 26.0, n_samples)

    records = []
    for f, ts in zip(flows, t_supplies):
        out = model.simulate(flow_rate_m3s=f, t_supply=ts)
        records.append({
            "airflow_m3s": f,
            "supply_temp_C": ts,
            "max_server_temp_C": out["max_T_server"],
            "fan_power_W": out["fan_power_W"],
            "pPUE": out["pPUE"],
        })

    df = pd.DataFrame(records)
    df.to_csv("results/parametric_cooling_dataset.csv", index=False)

    # 3. Train Random Forest Surrogate Model for Rapid Thermal Prediction
    X = df[["airflow_m3s", "supply_temp_C"]]
    y = df["max_server_temp_C"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)

    print(f"Surrogate Model R² Score: {r2_score(y_test, preds):.4f}")
    print(f"Surrogate Model MAE:      {mean_absolute_error(y_test, preds):.3f} °C")

    # 4. Find Optimal Operating Point (Minimize pPUE subject to T_server < 80°C)
    safe_configs = df[df["max_server_temp_C"] <= 80.0]
    best = safe_configs.loc[safe_configs["pPUE"].idxmin()]
    print("\n--- Optimal Energy-Efficient Operating Point ---")
    print(f"Airflow Rate:        {best['airflow_m3s']:.2f} m³/s")
    print(f"Supply Air Temp:     {best['supply_temp_C']:.1f} °C")
    print(f"Peak Server Temp:    {best['max_server_temp_C']:.1f} °C")
    print(f"Cooling Fan Power:   {best['fan_power_W']:.1f} W")
    print(f"Partial PUE (pPUE):  {best['pPUE']:.4f}")

    # Plot Pareto Trade-off: Cooling Power vs. Peak Temperature
    plt.figure(figsize=(8, 5))
    sc = plt.scatter(df["fan_power_W"], df["max_server_temp_C"], c=df["supply_temp_C"], cmap="coolwarm", alpha=0.8)
    plt.colorbar(sc, label="CRAC Supply Temperature (°C)")
    plt.axhline(80.0, color="black", linestyle="--", label="Target Safety Threshold (80°C)")
    plt.scatter(best["fan_power_W"], best["max_server_temp_C"], color="lime", edgecolor="black", s=140, zorder=5, label="Optimal Setpoint")
    plt.title("Thermal-Energy Trade-off: Fan Power vs. Peak Server Temperature")
    plt.xlabel("Cooling Fan Power Consumption (W)")
    plt.ylabel("Peak Server Temperature (°C)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/energy_thermal_tradeoff.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    run_parametric_and_ml_study()
