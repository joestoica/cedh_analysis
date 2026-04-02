"""
cEDH Tournament Analyzer
Streamlit app using the edhtop16.com GraphQL API.

Install dependencies:
    pip install streamlit requests pandas

Run:
   cd documents/cedh_site
   python -m streamlit run app.py
"""

import requests
import pandas as pd
import streamlit as st
from math import log1p

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
API_URL = "https://edhtop16.com/api/graphql"

DEFAULT_TIDS = [
    "ygg-cedh-commander-tournament-for-a-bayou-revised-hp",
    "ygg-cedh-commander-tournament-for-a-plateau-revised-hp",
    "ygg-cedh-commander-tournament-for-a-revised-taiga",
    "ygg-cedh-commander-tournament-for-a-badland-revised-hp-2",
    "ygg-cedh-commander-tournament-for-a-badland-revised-hp",
    "ygg-commander-tournament-for-a-bayou-revised-hp",
]

TOURNAMENT_QUERY = """
query GetTournament($TID: String!) {
  tournament(TID: $TID) {
    TID
    name
    tournamentDate
    size
    drawRate
    seatWinRate1
    seatWinRate2
    seatWinRate3
    seatWinRate4
    entries {
      standing
      wins
      losses
      draws
      decklist
      commander {
        name
      }
      player {
        name
        tag
      }
    }
  }
}
"""

# ─────────────────────────────────────────
# API
# ─────────────────────────────────────────
def fetch_tournament(tid: str) -> dict | None:
    tid = tid.strip().rstrip("/")
    # Accept full URLs or bare TIDs
    if "/" in tid:
        tid = tid.rstrip("/").split("/")[-1]
    try:
        resp = requests.post(
            API_URL,
            json={"query": TOURNAMENT_QUERY, "variables": {"TID": tid}},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("data", {}).get("tournament")
    except Exception as e:
        st.warning(f"Failed to fetch `{tid}`: {e}")
        return None


def fetch_all(tids: list[str]) -> list[dict]:
    results = []
    bar = st.progress(0, text="Fetching tournaments...")
    for i, tid in enumerate(tids):
        bar.progress((i) / len(tids), text=f"Fetching {i+1}/{len(tids)}: {tid.split('/')[-1]}")
        t = fetch_tournament(tid)
        if t:
            results.append(t)
    bar.progress(1.0, text="Done!")
    return results


# ─────────────────────────────────────────
# CLEAN NAME
# ─────────────────────────────────────────
def clean_name(raw: str | None) -> str:
    if not raw:
        return ""
    return raw.strip()


# ─────────────────────────────────────────
# BUILD STANDINGS DATAFRAME
# ─────────────────────────────────────────
def build_standings(tournaments: list[dict]) -> pd.DataFrame:
    rows = []
    for t in tournaments:
        for e in t.get("entries") or []:
            player = e.get("player") or {}
            commander = e.get("commander") or {}
            rows.append({
                "tournament":   t.get("name", ""),
                "date":         pd.to_datetime(t.get("tournamentDate"), errors="coerce"),
                "n_players":    t.get("size", 0),
                "place":        e.get("standing"),
                "player_name":  clean_name(player.get("name") or player.get("tag")),
                "commander":    commander.get("name", ""),
                "wins":         e.get("wins", 0) or 0,
                "losses":       e.get("losses", 0) or 0,
                "draws":        e.get("draws", 0) or 0,
                "deck_url":     e.get("decklist", ""),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────
# SUMMARIES
# ─────────────────────────────────────────
def commander_summary(standings: pd.DataFrame) -> pd.DataFrame:
    # Per-pilot stats for top pilot calculation
    pilot = (
        standings.groupby(["commander", "player_name"])
        .agg(
            pilot_entries=("place", "count"),
            pilot_wins=("wins", "sum"),
            pilot_games=("wins", lambda x: (x + standings.loc[x.index, "losses"] + standings.loc[x.index, "draws"]).sum()),
        )
        .reset_index()
    )
    pilot["pilot_wr"] = pilot["pilot_wins"] / pilot["pilot_games"].replace(0, float("nan"))
    pilot_valid = pilot.dropna(subset=["pilot_wr"])
    top_pilots = pilot_valid.loc[pilot_valid.groupby("commander")["pilot_wr"].idxmax()].rename(columns={
        "player_name":    "top_pilot",
        "pilot_entries":  "top_pilot_entries",
        "pilot_wins":     "top_pilot_wins",
        "pilot_games":    "top_pilot_games",
        "pilot_wr":       "top_pilot_wr",
    })

    standings["total_games"] = standings["wins"] + standings["losses"] + standings["draws"]

    cmd = (
        standings.groupby("commander")
        .agg(
            entries=("place", "count"),
            total_games=("total_games", "sum"),
            total_wins=("wins", "sum"),
            unique_pilots=("player_name", "nunique"),
            top4_finishes=("place", lambda x: (x <= 4).sum()),
            top16_finishes=("place", lambda x: (x <= 16).sum()),
            avg_place=("place", "mean"),
            avg_wins=("wins", "mean"),
            avg_losses=("losses", "mean"),
            avg_draws=("draws", "mean"),
        )
        .reset_index()
    )
    cmd["top4_rate"]  = cmd["top4_finishes"]  / cmd["entries"]
    cmd["win_rate"]   = cmd["total_wins"] / cmd["total_games"].replace(0, float("nan"))
    cmd["avg_place"]  = cmd["avg_place"].round(1)
    cmd["avg_wins"]   = cmd["avg_wins"].round(2)
    cmd["avg_losses"] = cmd["avg_losses"].round(2)
    cmd["avg_draws"]  = cmd["avg_draws"].round(2)

    cmd = cmd.merge(top_pilots[["commander", "top_pilot", "top_pilot_entries",
                                 "top_pilot_wins", "top_pilot_games", "top_pilot_wr"]],
                    on="commander", how="left")
    cmd["top_pilot_pct"]   = cmd["top_pilot_entries"] / cmd["entries"]
    cmd["win_rate_ex_top"] = (
        (cmd["total_wins"] - cmd["top_pilot_wins"]) /
        (cmd["total_games"] - cmd["top_pilot_games"]).replace(0, float("nan"))
    )
    cmd.loc[cmd["unique_pilots"] == 1, "win_rate_ex_top"] = float("nan")

    cmd = cmd[cmd["commander"] != ""].sort_values(["entries", "avg_place"],
                                                   ascending=[False, True])
    return cmd.drop(columns=["top_pilot_wins", "top_pilot_games"])


def player_summary(standings: pd.DataFrame) -> pd.DataFrame:
    standings = standings.copy()
    standings["total_games"] = standings["wins"] + standings["losses"] + standings["draws"]

    def finish_pts(place, n_players):
        if place == 1:   pts = 10
        elif place == 2: pts = 7
        elif place <= 4: pts = 5
        elif place <= 16:pts = 2
        else:            pts = 1
        return pts * log1p(n_players)

    standings["weighted_pts"] = standings.apply(
        lambda r: finish_pts(r["place"], r["n_players"]), axis=1
    )

    # Most played commander per player
    most_played = (
        standings.groupby(["player_name", "commander"])
        .size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("player_name")
        .rename(columns={"commander": "most_played_commander"})
        [["player_name", "most_played_commander"]]
    )

    p = (
        standings.groupby("player_name")
        .agg(
            tournaments=("tournament", "nunique"),
            total_games=("total_games", "sum"),
            top4s=("place", lambda x: (x <= 4).sum()),
            top16s=("place", lambda x: (x <= 16).sum()),
            best_place=("place", "min"),
            total_wins=("wins", "sum"),
            total_losses=("losses", "sum"),
            total_draws=("draws", "sum"),
            total_pts=("weighted_pts", "sum"),
            avg_pts=("weighted_pts", "mean"),
        )
        .reset_index()
    )
    p["win_rate"] = p["total_wins"] / p["total_games"].replace(0, float("nan"))
    p["total_pts"] = p["total_pts"].round(2)
    p["avg_pts"]   = p["avg_pts"].round(2)
    p = p.merge(most_played, on="player_name", how="left")
    p["rank"] = p["total_pts"].rank(ascending=False, method="min").astype(int)
    p = p.sort_values("rank")

    cols = ["rank", "player_name", "most_played_commander"] + [
        c for c in p.columns if c not in ("rank", "player_name", "most_played_commander")
    ]
    return p[cols]


def record_summary(standings: pd.DataFrame) -> pd.DataFrame:
    standings = standings.copy()
    standings["total_games"] = standings["wins"] + standings["losses"] + standings["draws"]

    r = (
        standings.groupby("commander")
        .agg(
            total_games=("total_games", "sum"),
            total_wins=("wins", "sum"),
            total_losses=("losses", "sum"),
            total_draws=("draws", "sum"),
        )
        .reset_index()
    )
    r["win_rate"]  = r["total_wins"]   / r["total_games"].replace(0, float("nan"))
    r["draw_rate"] = r["total_draws"]  / r["total_games"].replace(0, float("nan"))
    r["loss_rate"] = r["total_losses"] / r["total_games"].replace(0, float("nan"))
    return r.sort_values("total_wins", ascending=False)


def diversity_summary(tournaments: list[dict], standings: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in tournaments:
        t_standings = standings[standings["tournament"] == t.get("name", "")]
        n_players = t.get("size", 0) or len(t_standings)
        unique_cmds = t_standings["commander"].nunique()
        most_played = (
            t_standings["commander"].value_counts().idxmax()
            if len(t_standings) > 0 else ""
        )
        rows.append({
            "tournament":        t.get("name", ""),
            "date":              pd.to_datetime(t.get("tournamentDate"), errors="coerce"),
            "n_players":         n_players,
            "unique_commanders": unique_cmds,
            "diversity_pct":     round(unique_cmds / n_players, 4) if n_players else None,
            "most_played_cmd":   most_played,
        })
    return pd.DataFrame(rows).sort_values("date")


def seat_summary(tournaments: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for t in tournaments:
        name = t.get("name", "")
        date = pd.to_datetime(t.get("tournamentDate"), errors="coerce")
        rows.append({
            "tournament": name,
            "date":       date,
            "Seat 1":     t.get("seatWinRate1"),
            "Seat 2":     t.get("seatWinRate2"),
            "Seat 3":     t.get("seatWinRate3"),
            "Seat 4":     t.get("seatWinRate4"),
            "Draws":      t.get("drawRate"),
        })

    by_tournament = pd.DataFrame(rows).sort_values("date")

    long = by_tournament.melt(
        id_vars=["tournament", "date"],
        value_vars=["Seat 1", "Seat 2", "Seat 3", "Seat 4", "Draws"],
        var_name="seat",
        value_name="rate",
    ).dropna(subset=["rate"])

    composite = (
        long.groupby("seat")["rate"]
        .agg(avg_rate="mean", min_rate="min", max_rate="max")
        .reset_index()
        .rename(columns={"seat": "Seat / Outcome", "avg_rate": "Avg Rate",
                         "min_rate": "Min Rate", "max_rate": "Max Rate"})
        .sort_values("Seat / Outcome")
    )

    return by_tournament, composite, long


def render_table(
    df: pd.DataFrame,
    col_names: dict | None = None,
    dict_rows: list[tuple] | None = None,
    title: str | None = None,
) -> None:
    display = df.copy()
    for col in display.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        display[col] = display[col].dt.strftime("%Y-%m-%d")
    if col_names:
        display = display.rename(columns=col_names)
    table_html = display.to_html(index=False, escape=False, border=0)

    # Inject data-tip attributes on <th> elements for CSS hover tooltips
    if dict_rows:
        tip_map = {col: desc for col, desc in dict_rows}
        for col, desc in tip_map.items():
            safe = desc.replace('"', "&quot;")
            table_html = table_html.replace(
                f"<th>{col}</th>",
                f'<th data-tip="{safe}">{col}</th>',
            )

    # dict_html = ""
    # if dict_rows:
    #     rows = "".join(
    #         f"<tr><td><strong>{col}</strong></td><td>{desc}</td></tr>"
    #         for col, desc in dict_rows
    #     )
    #     dict_html = f"""
    #     <div class="dict-toggle">
    #       <details>
    #         <summary>Data Dictionary</summary>
    #         <table class="dict-table">
    #           <thead><tr><th>Column</th><th>Description</th></tr></thead>
    #           <tbody>{rows}</tbody>
    #         </table>
    #       </details>
    #     </div>"""

    title_html = f'<div class="tbl-title">{title}</div>' if title else ""
    st.markdown(
        f'<div class="tbl-container">{title_html}<div class="tbl-wrap">{table_html}</div></div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────
st.set_page_config(page_title="cEDH Tournament Analyzer", layout="wide")

st.markdown("""
<style>
  [data-testid="stSidebar"] { display: none; }
  .block-container { padding-top: 1.5rem; }
  .stApp, .main > div { background-color: #1C1C1C !important; }

  .tbl-wrap {
    overflow-x: auto;
    overflow-y: auto;
    max-height: 70vh;
    border-radius: 6px;
    border: 1px solid #404040;
    background-color: #2A2A2A;
  }
  .tbl-wrap table {
    border-collapse: collapse;
    font-size: 0.875rem;
    white-space: nowrap;
  }
  .tbl-wrap thead tr th {
    background-color: #333333;
    color: #ECECEC;
    padding: 8px 14px;
    text-align: left;
    position: sticky;
    top: 0;
    z-index: 1;
    border-bottom: 2px solid #D97757;
    overflow: visible;
}
.tbl-wrap thead tr th[data-tip] { cursor: help; }
.tbl-wrap thead tr th[data-tip]::after {
    content: attr(data-tip);
    position: absolute;
    top: 100%;
    left: 0;
    background: #1C1C1C;
    border: 1px solid #D97757;
    color: #ECECEC;
    padding: 5px 10px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: normal;
    line-height: 1.5;
    white-space: normal;
    max-width: 240px;
    z-index: 9999;
    pointer-events: none;
    display: none;
}
.tbl-wrap thead tr th[data-tip]:hover::after { display: block; }
  .tbl-wrap tbody tr { background-color: #2A2A2A; color: #ECECEC; }
  .tbl-wrap tbody tr:nth-child(even) { background-color: #252525; }
  .tbl-wrap tbody tr:hover { background-color: #383838; }
  .tbl-wrap tbody td {
    padding: 6px 14px;
    border-top: 1px solid #404040;
    color: #ECECEC;
  }
  .tbl-wrap tbody td:first-child { color: #ECECEC; }
  .tbl-wrap thead tr th:first-child { border-left: 3px solid #D97757; }

  .tbl-container { width: fit-content; margin: 0 auto; }
  .tbl-title { font-size: 1.2rem; font-weight: 600; color: #ECECEC; margin-bottom: 6px; }
  .dict-toggle { text-align: right; margin-top: 6px; }
  .dict-toggle details > summary {
    display: inline-block;
    cursor: pointer;
    list-style: none;
    padding: 3px 10px;
    background: #333333;
    border: 1px solid #404040;
    border-radius: 4px;
    color: #A0A0A0;
    font-size: 0.78rem;
  }
  .dict-toggle details > summary:hover { color: #ECECEC; border-color: #D97757; }
  .dict-toggle details[open] > summary { color: #D97757; border-color: #D97757; }
  .dict-table {
    border-collapse: collapse;
    font-size: 1rem;
    margin-top: 4px;
    margin-left: auto;
    text-align: left;
    width: auto;
    max-width: 600px;
    border: 1px solid #404040;
    border-radius: 4px;
    overflow: hidden;
  }
  .dict-table thead tr th {
    background-color: #333333;
    color: #A0A0A0;
    padding: 4px 10px;
    text-align: left;
    border-bottom: 1px solid #D97757;
    font-weight: 600;
    white-space: nowrap;
  }
  .dict-table tbody tr { background-color: #2A2A2A; }
  .dict-table tbody tr:nth-child(even) { background-color: #252525; }
  .dict-table tbody tr:hover { background-color: #383838; }
  .dict-table tbody td {
    padding: 3px 10px;
    color: #ECECEC;
    border-top: 1px solid #404040;
    line-height: 1.3;
  }
  .dict-table tbody td:first-child { color: #D97757; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)


st.title("cEDH Tournament Analyzer")
st.markdown(
    'Tournament data sourced from <a href="https://edhtop16.com/about" target="_blank" style="color:#D97757;">edhtop16.com</a>.',
    unsafe_allow_html=True,
)

# ── Input ──────────────────────────────────────────────────────────────────────
with st.expander("⚙️ Tournament URLs / TIDs", expanded=True):
    st.markdown(
        "Paste full URLs like `https://edhtop16.com/tournament/some-slug` "
        "or just the slug `some-slug`, one per line."
    )
    raw_input = st.text_area(
        "Tournament URLs or TIDs (one per line)",
        value="\n".join(DEFAULT_TIDS),
        height=220,
        label_visibility="collapsed",
    )
    run = st.button("Analyze", type="primary")
    if "load_summary" in st.session_state:
        st.success(st.session_state["load_summary"])

# ── Run ────────────────────────────────────────────────────────────────────────
if run or "tournaments" in st.session_state:
    if run:
        for key in ["tournaments", "load_summary"]:
            st.session_state.pop(key, None)
        tids = [line.strip() for line in raw_input.splitlines() if line.strip()]
        if not tids:
            st.error("Please enter at least one URL or TID.")
            st.stop()
        with st.spinner("Fetching..."):
            tournaments = fetch_all(tids)
        if not tournaments:
            st.error("No tournaments could be fetched. Check your TIDs.")
            st.stop()
        st.session_state["tournaments"] = tournaments

    tournaments = st.session_state["tournaments"]
    standings   = build_standings(tournaments)

    cmd_df  = commander_summary(standings)
    play_df = player_summary(standings)
    rec_df  = record_summary(standings)
    div_df  = diversity_summary(tournaments, standings)
    seat_by_t, seat_comp, seat_long = seat_summary(tournaments)

    st.session_state["load_summary"] = f"✓ {len(tournaments)} tournament(s) loaded — {len(standings)} entries."

    tabs = st.tabs([
        "Commander Summary",
        "Player Summary",
        "Records",
        "Seat Win Rates",
        "Diversity",
    ])

    # ── Commander Summary ──────────────────────────────────────────────────────
    with tabs[0]:
        cmd_col_f, cmd_col_s = st.columns([4, 1])
        with cmd_col_f:
            with st.expander("Filters"):
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    cmd_name    = st.text_input("Commander contains", key="cmd_name", value="")
                    cmd_min_ent = st.number_input("Min entries", min_value=1, value=1, step=1, key="cmd_min_ent")
                with fc2:
                    cmd_min_g   = st.number_input("Min total games", min_value=1, value=1, step=1, key="cmd_min_g")
                    cmd_min_pil = st.number_input("Min unique pilots", min_value=1, value=1, step=1, key="cmd_min_pil")
                with fc3:
                    cmd_min_wr  = st.number_input("Min win rate", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.2f", key="cmd_min_wr")
                    cmd_max_pl  = st.number_input("Max avg place", min_value=1, value=999, step=1, key="cmd_max_pl")
        with cmd_col_s:
            with st.expander("Sort"):
                cmd_sort_by  = st.selectbox("By", ["Entries", "Total Games", "Total Wins", "Win Rate", "Avg Place", "Top 4 Finishes", "Unique Pilots", "Commander"], key="cmd_sort_by", label_visibility="collapsed")
                cmd_sort_asc = st.radio("Direction", ["Desc", "Asc"], key="cmd_sort_dir", horizontal=True) == "Asc"

        df = cmd_df.copy()
        if cmd_name:
            df = df[df["commander"].str.contains(cmd_name, case=False, na=False)]
        df = df[(df["entries"] >= cmd_min_ent) & (df["total_games"] >= cmd_min_g) &
                (df["unique_pilots"] >= cmd_min_pil) & (df["win_rate"].fillna(0) >= cmd_min_wr) &
                (df["avg_place"] <= cmd_max_pl)]
        _cmd_sort_col = {"Entries":"entries","Total Games":"total_games","Total Wins":"total_wins","Win Rate":"win_rate","Avg Place":"avg_place","Top 4 Finishes":"top4_finishes","Unique Pilots":"unique_pilots","Commander":"commander"}[cmd_sort_by]
        df = df.sort_values(_cmd_sort_col, ascending=cmd_sort_asc, na_position="last")
        for col in ["top4_rate", "win_rate", "win_rate_ex_top", "top_pilot_pct", "top_pilot_wr"]:
            if col in df.columns:
                df[col] = df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
        render_table(df, {
            "commander":         "Commander",
            "entries":           "Entries",
            "total_games":       "Total Games",
            "total_wins":        "Total Wins",
            "unique_pilots":     "Unique Pilots",
            "top4_finishes":     "Top 4 Finishes",
            "top16_finishes":    "Top 16 Finishes",
            "avg_place":         "Avg Place",
            "avg_wins":          "Avg Wins",
            "avg_losses":        "Avg Losses",
            "avg_draws":         "Avg Draws",
            "top4_rate":         "Top 4 Rate",
            "win_rate":          "Win Rate",
            "win_rate_ex_top":   "Win Rate (excl. Top Pilot)",
            "top_pilot":         "Top Pilot",
            "top_pilot_entries": "Top Pilot Entries",
            "top_pilot_pct":     "Top Pilot Entry %",
            "top_pilot_wr":      "Top Pilot Win Rate",
        }, dict_rows=[
            ("Commander",              "Commander card(s) used in the deck"),
            ("Entries",                "Number of tournament entries with this commander"),
            ("Total Games",            "Total individual games played across all entries"),
            ("Total Wins",             "Total game wins across all entries"),
            ("Unique Pilots",          "Number of distinct players who played this commander"),
            ("Top 4 Finishes",         "Times this commander finished in the top 4 of a tournament"),
            ("Top 16 Finishes",        "Times this commander finished in the top 16 of a tournament"),
            ("Avg Place",              "Average finishing position across entries"),
            ("Avg Wins",                "Average game wins per tournament entry"),
            ("Avg Losses",             "Average game losses per tournament entry"),
            ("Avg Draws",              "Average game draws per tournament entry"),
            ("Top 4 Rate",             "Fraction of entries that finished in the top 4"),
            ("Win Rate",               "Wins / total games"),
            ("Win Rate (excl. Top Pilot)", "Win rate with the top pilot's results removed"),
            ("Top Pilot",              "Player with the highest win rate on this commander"),
            ("Top Pilot Entries",      "Number of entries by the top pilot"),
            ("Top Pilot Entry %",      "Share of this commander's entries piloted by the top pilot"),
            ("Top Pilot Win Rate",     "Win rate of the top pilot specifically"),
        ])

    # ── Player Summary ─────────────────────────────────────────────────────────
    with tabs[1]:
        play_col_f, play_col_s = st.columns([4, 1])
        with play_col_f:
            with st.expander("Filters"):
                fp1, fp2, fp3 = st.columns(3)
                with fp1:
                    play_name   = st.text_input("Player contains", key="play_name", value="")
                    play_min_g  = st.number_input("Min total games", min_value=1, value=1, step=1, key="play_min_g")
                with fp2:
                    play_min_t  = st.number_input("Min tournaments", min_value=1, value=1, step=1, key="play_min_t")
                    play_min_wr = st.number_input("Min win rate", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.2f", key="play_min_wr")
                with fp3:
                    play_min_t4 = st.number_input("Min top 4 finishes", min_value=0, value=0, step=1, key="play_min_t4")
                    play_cmd    = st.text_input("Most played commander contains", key="play_cmd", value="")
        with play_col_s:
            with st.expander("Sort"):
                play_sort_by  = st.selectbox("By", ["Total Points", "Rank", "Win Rate", "Total Games", "Top 4 Finishes", "Best Place", "Player"], key="play_sort_by", label_visibility="collapsed")
                play_sort_asc = st.radio("Direction", ["Desc", "Asc"], key="play_sort_dir", horizontal=True) == "Asc"

        df = play_df.copy()
        if play_name:
            df = df[df["player_name"].str.contains(play_name, case=False, na=False)]
        if play_cmd:
            df = df[df["most_played_commander"].str.contains(play_cmd, case=False, na=False)]
        df = df[(df["total_games"] >= play_min_g) & (df["tournaments"] >= play_min_t) &
                (df["win_rate"].fillna(0) >= play_min_wr) & (df["top4s"] >= play_min_t4)]
        _play_sort_col = {"Total Points":"total_pts","Rank":"rank","Win Rate":"win_rate","Total Games":"total_games","Top 4 Finishes":"top4s","Best Place":"best_place","Player":"player_name"}[play_sort_by]
        df = df.sort_values(_play_sort_col, ascending=play_sort_asc, na_position="last")
        df["win_rate"] = df["win_rate"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
        render_table(df, {
            "rank":                  "Rank",
            "player_name":           "Player",
            "most_played_commander": "Most Played Commander",
            "tournaments":           "Tournaments",
            "total_games":           "Total Games",
            "top4s":                 "Top 4 Finishes",
            "top16s":                "Top 16 Finishes",
            "best_place":            "Best Place",
            "total_wins":            "Total Wins",
            "total_losses":          "Total Losses",
            "total_draws":           "Total Draws",
            "total_pts":             "Total Points",
            "avg_pts":               "Avg Points",
            "win_rate":              "Win Rate",
        }, dict_rows=[
            ("Rank",                  "Overall ranking by total weighted points"),
            ("Player",                "Player name or tag"),
            ("Most Played Commander", "Commander this player has entered most across all tournaments"),
            ("Tournaments",           "Number of distinct tournaments entered"),
            ("Total Games",           "Total individual games played"),
            ("Top 4 Finishes",         "Number of top 4 placements across all tournaments"),
            ("Top 16 Finishes",        "Number of top 16 placements across all tournaments"),
            ("Best Place",            "Best finishing position across all entries"),
            ("Total Wins",            "Total game wins across all tournaments"),
            ("Total Losses",          "Total game losses across all tournaments"),
            ("Total Draws",           "Total game draws across all tournaments"),
            ("Total Points",          "Weighted finish points: (1st=10, 2nd=7, top4=5, top16=2, else=1) × ln(1 + field size)"),
            ("Avg Points",            "Average points per tournament entry"),
            ("Win Rate",              "Wins / total games"),
        ])

    # ── Records ────────────────────────────────────────────────────────────────
    with tabs[2]:
        rec_col_f, rec_col_s = st.columns([4, 1])
        with rec_col_f:
            with st.expander("Filters"):
                fr1, fr2, fr3 = st.columns(3)
                with fr1:
                    rec_name   = st.text_input("Commander contains", key="rec_name", value="")
                    rec_min_g  = st.number_input("Min total games", min_value=1, value=1, step=1, key="rec_min_g")
                with fr2:
                    rec_min_wr = st.number_input("Min win rate", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.2f", key="rec_min_wr")
                    rec_max_lr = st.number_input("Max loss rate", min_value=0.0, max_value=1.0, value=1.0, step=0.01, format="%.2f", key="rec_max_lr")
                with fr3:
                    rec_min_w  = st.number_input("Min total wins", min_value=0, value=0, step=1, key="rec_min_w")
        with rec_col_s:
            with st.expander("Sort"):
                rec_sort_by  = st.selectbox("By", ["Total Wins", "Total Games", "Win Rate", "Loss Rate", "Commander"], key="rec_sort_by", label_visibility="collapsed")
                rec_sort_asc = st.radio("Direction", ["Desc", "Asc"], key="rec_sort_dir", horizontal=True) == "Asc"

        df = rec_df.copy()
        if rec_name:
            df = df[df["commander"].str.contains(rec_name, case=False, na=False)]
        df = df[(df["total_games"] >= rec_min_g) & (df["win_rate"].fillna(0) >= rec_min_wr) &
                (df["loss_rate"].fillna(1) <= rec_max_lr) & (df["total_wins"] >= rec_min_w)]
        _rec_sort_col = {"Total Wins":"total_wins","Total Games":"total_games","Win Rate":"win_rate","Loss Rate":"loss_rate","Commander":"commander"}[rec_sort_by]
        df = df.sort_values(_rec_sort_col, ascending=rec_sort_asc, na_position="last")
        for col in ["win_rate", "draw_rate", "loss_rate"]:
            df[col] = df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
        render_table(df, {
            "commander":    "Commander",
            "total_games":  "Total Games",
            "total_wins":   "Total Wins",
            "total_losses": "Total Losses",
            "total_draws":  "Total Draws",
            "win_rate":     "Win Rate",
            "draw_rate":    "Draw Rate",
            "loss_rate":    "Loss Rate",
        }, dict_rows=[
            ("Commander",    "Commander card(s) used in the deck"),
            ("Total Games",  "Total individual games played across all entries"),
            ("Total Wins",   "Total game wins across all entries"),
            ("Total Losses", "Total game losses across all entries"),
            ("Total Draws",  "Total game draws across all entries"),
            ("Win Rate",     "Wins / total games"),
            ("Draw Rate",    "Draws / total games"),
            ("Loss Rate",    "Losses / total games"),
        ])

    # ── Seat Win Rates ─────────────────────────────────────────────────────────
    with tabs[3]:
        seat_left, seat_right = st.columns([1, 2])

        with seat_left:
            st.subheader("Composite (all tournaments)")
            for col in ["Avg Rate", "Min Rate", "Max Rate"]:
                seat_comp[col] = seat_comp[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
            render_table(seat_comp, dict_rows=[
                ("Seat / Outcome", "Seat position (1-4) at the table, or Draws as an outcome"),
                ("Avg Rate",       "Average win/draw rate for this seat across all tournaments"),
                ("Min Rate",       "Lowest observed rate across tournaments"),
                ("Max Rate",       "Highest observed rate across tournaments"),
            ])

        with seat_right:
            st.subheader("By Tournament")
            st.markdown('<div style="margin-top:-1rem">', unsafe_allow_html=True)
            render_table(seat_by_t, {"tournament": "Tournament", "date": "Date"}, dict_rows=[
                ("Tournament", "Tournament name"),
                ("Date",       "Date the tournament was held"),
                ("Seat 1",     "Win rate for players seated in position 1"),
                ("Seat 2",     "Win rate for players seated in position 2"),
                ("Seat 3",     "Win rate for players seated in position 3"),
                ("Seat 4",     "Win rate for players seated in position 4"),
                ("Draws",      "Rate at which games ended in a draw"),
            ])
            st.markdown('</div>', unsafe_allow_html=True)

    # ── Diversity ──────────────────────────────────────────────────────────────
    with tabs[4]:
        _, div_col_s = st.columns([4, 1])
        with div_col_s:
            with st.expander("Sort"):
                div_sort_by  = st.selectbox("By", ["Date", "Players", "Unique Commanders", "Diversity %", "Tournament"], key="div_sort_by", label_visibility="collapsed")
                div_sort_asc = st.radio("Direction", ["Desc", "Asc"], key="div_sort_dir", horizontal=True) == "Asc"
        _div_sort_col = {"Date":"date","Players":"n_players","Unique Commanders":"unique_commanders","Diversity %":"diversity_pct","Tournament":"tournament"}[div_sort_by]
        render_table(div_df.sort_values(_div_sort_col, ascending=div_sort_asc), {
            "tournament":        "Tournament",
            "date":              "Date",
            "n_players":         "Players",
            "unique_commanders": "Unique Commanders",
            "diversity_pct":     "Diversity %",
            "most_played_cmd":   "Most Played Commander",
        }, dict_rows=[
            ("Tournament",         "Tournament name"),
            ("Date",               "Date the tournament was held"),
            ("Players",            "Total number of players in the tournament"),
            ("Unique Commanders",  "Number of distinct commanders in the field"),
            ("Diversity %",        "Unique commanders / total players — higher means a more varied meta"),
            ("Most Played Commander", "The commander with the most entries in this tournament"),
        ])

else:
    st.info("Enter tournament URLs or TIDs above and click **Analyze**.")
