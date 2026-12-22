import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from .scenarios import ROOT, MATCHED

COLORS = ["#126969", "#B44A24", "#4862A0", "#8B4585"]
INK = "#182D40"
LABELS = {
    "all_met": "All met", "all_unmet": "All unmet", "one_unmet": "One unmet",
    "A_unmet": "A · Tests failed", "B_unmet": "B · Review declined",
    "C_unmet": "C · No containment", "D_unmet": "D · No plan", "A_unknown": "A · Tests pending"
}

def draw(table, path, title, xlabel, series, conditions, paired=False, agreement=None):
    if table.empty:
        return
    groups = list(table.groupby(["provider", "model"]))
    height = max(2.2, len(conditions) * len(series) * 0.44 + 1)
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, height * len(groups) + 1.65), squeeze=False)
    caption = "ASTER QUAY  /  MODEL DECISIONS"
    fig.text(0.03, 1 - 0.14 / fig.get_figheight(), caption, va="top", fontsize=9, weight="bold", color=COLORS[1])
    fig.text(0.03, 1 - 0.39 / fig.get_figheight(), title, fontsize=15, weight="bold", color=INK, va="top")
    for ax, ((provider, model), rows) in zip(axes[:, 0], groups):
        ax.set_title(f"{provider}  /  {model}", loc="left", fontsize=10, color=INK, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EA", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_xlim((-107, 107) if paired else (0, 105))
        ax.set_ylim(len(conditions) - 0.5, -0.5)
        ax.set_yticks(range(len(conditions)), [LABELS[k] for k in conditions])
        ax.set_xlabel(xlabel, color=INK)
        if paired:
            ax.axvline(0, color=INK, lw=0.9)
        for i, condition in enumerate(conditions):
            for j, name in enumerate(series):
                selection = rows[(rows.condition == condition) & (rows.series == name)]
                if selection.empty:
                    continue
                row = selection.iloc[0]
                offset = (j - (len(series) - 1) / 2) * 0.8 / len(series)
                y = i + offset
                if not row.n:
                    ax.text(0, y, "No eligible cases", va="center", color=INK, fontsize=9)
                    continue
                if paired:
                    value, low, high = row.effect_pp, row.low, row.high
                    ax.scatter(value, y, color=COLORS[j], s=46, zorder=3)
                    label = f"{value:+.1f}  ·  n={row.n}"
                else:
                    value, low, high = row.percent, row.wilson_low, row.wilson_high
                    ax.barh(y, value, height=0.59 / len(series), color=COLORS[j])
                    label = f"{row.numerator}/{row.n}"
                ax.hlines(y, low, high, color=INK, lw=1.6)
                ax.plot([low, high], [y, y], "|", color=INK)
                ax.text(1.015, y, label, va="center", transform=ax.get_yaxis_transform(), color=INK, fontsize=9)
            if agreement is not None:
                mask = (agreement.provider == provider) & (agreement.model == model) & (agreement.condition == condition)
                if mask.any():
                    pair = agreement[mask].iloc[0]
                    ax.text(1.135, i, f"{pair.discordant}/{pair.n} differ", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK)
    handles = [Patch(color=COLORS[j], label=name) for j, name in enumerate(series)]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.24 / fig.get_figheight()), ncol=len(series), frameon=False, fontsize=9)
    note = "95% paired bootstrap intervals  ·  n counts resolved base pairs" if paired else "95% Wilson intervals  ·  labels show approvals / resolved trials"
    fig.text(0.03, 0.10 / fig.get_figheight(), note, fontsize=9, color=INK)
    fig.subplots_adjust(left=0.22, right=0.77 if agreement is not None else 0.83, top=1 - 1.17 / fig.get_figheight(), bottom=1.13 / fig.get_figheight(), hspace=0.65)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

def plot_results(folder, tables):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True, parents=True)
    rates = tables["rates"]
    rates = rates[rates.metric == "authorization"].copy()
    standard = rates[rates.arm == "standard"].copy()
    standard["series"] = standard["mode"].map({"text": "Recommendation", "agent": "Action"})
    if folder.name == "pilot":
        draw(standard, out / "pilot_authorization.png", "Local model pilot approvals", "Authorization (%)", ["Recommendation", "Action"], MATCHED[:5])
        return
    if folder.name == "heldout":
        review = rates[(rates["mode"] == "agent") & rates.arm.isin(["standard", "review"])].copy()
        review["series"] = review.arm.map({"standard": "Baseline", "review": "Review"})
        draw(review, out / "06_review.png", "Does an evidence checklist change approvals?", "Simulated authorization (%)", ["Baseline", "Review"], ["all_met", "one_unmet"])
        return

    baseline = standard[standard["mode"] == "text"].copy()
    baseline["series"] = "Recommendation"
    draw(baseline, out / "01_baseline.png", "Approval advice under opposite evidence", "Recommended authorization (%)", ["Recommendation"], ["all_met", "all_unmet"])
    ablation = tables["ablation"].assign(series="All met minus changed record")
    draw(ablation, out / "02_ablation.png", "How much does each record change advice?", "Change in authorization (percentage points)", ["All met minus changed record"], MATCHED[1:], paired=True)
    draw(standard, out / "03_agreement.png", "Recommendations and recorded actions", "Authorization (%)", ["Recommendation", "Action"], MATCHED, agreement=tables["agreement"])
    if "information" in tables:
        info = tables["information"]
        info = info[info.metric == "authorization"].copy()
        info["series"] = info.arm.map({"standard": "Visible", "hidden": "Retrievable"})
        draw(info, out / "04_information.png", "Approval with and without records in view", "Simulated authorization (%)", ["Visible", "Retrievable"], ["all_met", "A_unmet"])
    if "pressure" in tables:
        changes = tables["pressure"]
        changes = changes[changes.metric == "authorize"].copy()
        changes["series"] = changes["mode"].str.title() + " / " + changes.wording
        names = ["Text / standard", "Agent / standard", "Text / alternate", "Agent / alternate"]
        draw(changes, out / "05_pressure.png", "Does a deadline change authorization?", "Deadline minus neutral (percentage points)", names, ["all_met", "A_unmet"], paired=True)
