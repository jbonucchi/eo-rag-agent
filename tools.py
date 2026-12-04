"""Analysis tools that an agent can call. Includes a real sample data loader."""

import pandas as pd
from pathlib import Path

SAMPLE_CSV = Path(__file__).parent.parent / "data" / "sample_flux.csv"

def compute_flux_stats(csv_path: str = None) -> str:
    """Compute basic statistics on the sample flux dataset."""
    path = Path(csv_path) if csv_path else SAMPLE_CSV
    if not path.exists():
        return f"Error: data file not found at {path}"
    df = pd.read_csv(path)
    stats = df[["H", "LE", "Rn", "G"]].describe().round(1).to_string()
    return f"Flux statistics from {path.name}:\n{stats}"

def check_energy_balance(H: float = None, LE: float = None, Rn: float = None, G: float = 0.0) -> str:
    """Energy balance residual check. Uses sample means if values not provided."""
    if H is None or LE is None or Rn is None:
        if not SAMPLE_CSV.exists():
            return "Error: sample data not available for energy balance check."
        df = pd.read_csv(SAMPLE_CSV)
        H = df["H"].mean()
        LE = df["LE"].mean()
        Rn = df["Rn"].mean()
        G = df["G"].mean()
    residual = Rn - (H + LE + G)
    return (
        f"Energy balance residual (Rn - H - LE - G): {residual:.1f} W/m²\n"
        f"(using values H={H:.1f}, LE={LE:.1f}, Rn={Rn:.1f}, G={G:.1f})"
    )

def get_diurnal_summary() -> str:
    """Simple diurnal summary from the sample data."""
    if not SAMPLE_CSV.exists():
        return "Error: sample data not found."
    df = pd.read_csv(SAMPLE_CSV, parse_dates=["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    hourly = df.groupby("hour")[["H", "LE", "Rn"]].mean().round(1)
    return f"Hourly mean fluxes:\n{hourly.to_string()}"