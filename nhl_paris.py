"""
NHL PARIS - Appli de stats + suggestions de paris
-------------------------------------------------
Installation (une seule fois) :
    pip install streamlit pandas requests anthropic

Lancement :
    streamlit run nhl_paris.py

Données : API officielle NHL (api-web.nhle.com), gratuite, sans clé.
Mise à jour auto : les données sont rechargées toutes les 10 min (après chaque match
les game logs des joueurs contiennent le nouveau match). Bouton "Rafraîchir" pour forcer.

Option IA (analyse rédigée par Claude) : définir la variable d'environnement
    ANTHROPIC_API_KEY=sk-ant-...
"""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

BASE = "https://api-web.nhle.com/v1"
PARIS = ZoneInfo("Europe/Paris")
FAV_FILE = "favoris_nhl.json"
CACHE_TTL = 600  # secondes (10 min)

# Poids du modèle de projection (somme = 1)
W_L5, W_L10, W_L15, W_SAISON = 0.20, 0.30, 0.20, 0.30

st.set_page_config(page_title="NHL Paris", page_icon="🏒", layout="wide")


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def api(path: str):
    r = requests.get(BASE + path, timeout=20)
    r.raise_for_status()
    return r.json()


def safe_api(path: str, default):
    try:
        return api(path)
    except Exception:
        return default


def games_of_day(d: date):
    data = safe_api(f"/schedule/{d.isoformat()}", {})
    for day in data.get("gameWeek", []):
        if day.get("date") == d.isoformat():
            return day.get("games", [])
    return []


def games_table(games):
    rows = []
    for g in games:
        try:
            heure = (
                datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
                .astimezone(PARIS)
                .strftime("%H:%M")
            )
        except Exception:
            heure = "?"
        a, h = g["awayTeam"], g["homeTeam"]
        score = ""
        if a.get("score") is not None and h.get("score") is not None:
            score = f'{a["score"]} - {h["score"]}'
        rows.append(
            {
                "Heure (Paris)": heure,
                "Extérieur": a["abbrev"],
                "Domicile": h["abbrev"],
                "Score": score,
                "État": g.get("gameState", ""),
            }
        )
    return pd.DataFrame(rows)


def games_map(games):
    """team -> (adversaire, est_a_domicile)"""
    m = {}
    for g in games:
        a, h = g["awayTeam"]["abbrev"], g["homeTeam"]["abbrev"]
        m[a] = (h, False)
        m[h] = (a, True)
    return m


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def goals_against_per_game():
    data = safe_api("/standings/now", {})
    ga = {}
    for t in data.get("standings", []):
        ab = t["teamAbbrev"]["default"]
        gp = t.get("gamesPlayed", 0) or 1
        g_against = t.get("goalAgainst", t.get("goalsAgainst", 0))
        ga[ab] = g_against / gp
    avg = sum(ga.values()) / len(ga) if ga else 3.0
    return ga, avg


def fetch_log(pid):
    return safe_api(f"/player/{pid}/game-log/now", {}).get("gameLog", [])


@st.cache_data(ttl=CACHE_TTL, show_spinner="Chargement des joueurs et de leurs derniers matchs…")
def load_players(teams: tuple, top_k: int):
    rows = []
    for t in teams:
        sk = safe_api(f"/club-stats/{t}/now", {}).get("skaters", [])
        sk = [s for s in sk if s.get("gamesPlayed", 0) >= 5]
        sk.sort(key=lambda s: s.get("points", 0), reverse=True)
        for s in sk[:top_k]:
            rows.append(
                {
                    "id": s["playerId"],
                    "Joueur": f'{s["firstName"]["default"]} {s["lastName"]["default"]}',
                    "Équipe": t,
                    "Pos": s.get("positionCode", ""),
                    "GP": s.get("gamesPlayed", 0),
                    "S_buts": s.get("goals", 0),
                    "S_passes": s.get("assists", 0),
                    "S_pts": s.get("points", 0),
                    "S_tirs": s.get("shots", 0),
                }
            )
    with ThreadPoolExecutor(16) as ex:
        logs = list(ex.map(fetch_log, [r["id"] for r in rows]))
    return rows, {r["id"]: lg for r, lg in zip(rows, logs)}


# ----------------------------------------------------------------------------
# Stats
# ----------------------------------------------------------------------------
def avg(log, key):
    return sum(x.get(key, 0) for x in log) / len(log) if log else 0.0


def pct(log, key, seuil=1):
    return 100 * sum(1 for x in log if x.get(key, 0) >= seuil) / len(log) if log else 0.0


def streak_points(log):
    c = 0
    for x in log:  # le plus récent d'abord
        if x.get("points", 0) >= 1:
            c += 1
        else:
            break
    return c


def build_df(rows, logs, n):
    out = []
    for r in rows:
        lg = logs.get(r["id"], [])
        w = lg[:n]
        if not w:
            continue
        out.append(
            {
                "Joueur": r["Joueur"],
                "Équipe": r["Équipe"],
                "Pos": r["Pos"],
                f"Matchs (L{n})": len(w),
                f"Buts L{n}": sum(x.get("goals", 0) for x in w),
                f"Passes L{n}": sum(x.get("assists", 0) for x in w),
                f"Pts L{n}": sum(x.get("points", 0) for x in w),
                f"Tirs/match L{n}": round(avg(w, "shots"), 2),
                "% match avec but": round(pct(w, "goals"), 0),
                "% match avec passe": round(pct(w, "assists"), 0),
                "% match avec point": round(pct(w, "points"), 0),
                "% match 3+ tirs": round(pct(w, "shots", 3), 0),
                "Série pts": streak_points(lg),
                "Buts L5": sum(x.get("goals", 0) for x in lg[:5]),
                "Buts L10": sum(x.get("goals", 0) for x in lg[:10]),
                "Buts L15": sum(x.get("goals", 0) for x in lg[:15]),
                "Pts L5": sum(x.get("points", 0) for x in lg[:5]),
                "Pts L10": sum(x.get("points", 0) for x in lg[:10]),
                "Pts L15": sum(x.get("points", 0) for x in lg[:15]),
                "Buts saison": r["S_buts"],
                "Pts saison": r["S_pts"],
                "GP": r["GP"],
            }
        )
    return pd.DataFrame(out)


def blended_rate(log, key, season_total, gp):
    return (
        W_L5 * avg(log[:5], key)
        + W_L10 * avg(log[:10], key)
        + W_L15 * avg(log[:15], key)
        + W_SAISON * (season_total / max(gp, 1))
    )


def poisson_at_least(lam, k):
    return 1 - sum(math.exp(-lam) * lam**i / math.factorial(i) for i in range(k))


def projections(rows, logs, gmap):
    ga, ga_avg = goals_against_per_game()
    out = []
    for r in rows:
        if r["Équipe"] not in gmap:
            continue
        lg = logs.get(r["id"], [])
        if len(lg) < 5:
            continue
        opp, home = gmap[r["Équipe"]]
        f_opp = min(1.25, max(0.80, ga.get(opp, ga_avg) / ga_avg))
        f_home = 1.03 if home else 0.97
        f = f_opp * f_home

        lam_g = blended_rate(lg, "goals", r["S_buts"], r["GP"]) * f
        lam_a = blended_rate(lg, "assists", r["S_passes"], r["GP"]) * f
        lam_p = blended_rate(lg, "points", r["S_pts"], r["GP"]) * f
        lam_s = blended_rate(lg, "shots", r["S_tirs"], r["GP"]) * (f_home)

        p_but = 1 - math.exp(-lam_g)
        p_passe = 1 - math.exp(-lam_a)
        p_pt = 1 - math.exp(-lam_p)
        p_tirs3 = poisson_at_least(lam_s, 3)
        out.append(
            {
                "Joueur": r["Joueur"],
                "Équipe": r["Équipe"],
                "Adversaire": ("vs " if home else "@ ") + opp,
                "P(but) %": round(100 * p_but, 1),
                "Cote juste but": round(1 / p_but, 2) if p_but > 0 else None,
                "P(passe) %": round(100 * p_passe, 1),
                "Cote juste passe": round(1 / p_passe, 2) if p_passe > 0 else None,
                "P(1+ point) %": round(100 * p_pt, 1),
                "Cote juste point": round(1 / p_pt, 2) if p_pt > 0 else None,
                "Tirs attendus": round(lam_s, 2),
                "P(3+ tirs) %": round(100 * p_tirs3, 1),
            }
        )
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Favoris
# ----------------------------------------------------------------------------
def load_favs():
    if os.path.exists(FAV_FILE):
        try:
            with open(FAV_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_favs(favs):
    with open(FAV_FILE, "w", encoding="utf-8") as f:
        json.dump(favs, f, ensure_ascii=False)


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
st.title("🏒 NHL Paris : stats, favoris & suggestions")

with st.sidebar:
    st.header("Réglages")
    jour = st.date_input("Date des matchs (date NHL)", value=date.today())
    n = st.radio("Fenêtre de forme", [5, 10, 15, 20], index=1, horizontal=True, format_func=lambda x: f"{x} derniers")
    top_k = st.slider("Joueurs analysés par équipe (top points)", 6, 20, 12)
    toutes = st.checkbox("Inclure toutes les équipes (plus lent)", value=False)
    if st.button("🔄 Rafraîchir les données"):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Mise à jour auto toutes les {CACHE_TTL // 60} min. Dernier chargement : {datetime.now(PARIS):%H:%M:%S}")

games = games_of_day(jour)
gmap = games_map(games)

if toutes:
    standings = safe_api("/standings/now", {}).get("standings", [])
    teams = tuple(sorted(t["teamAbbrev"]["default"] for t in standings))
else:
    teams = tuple(sorted(gmap.keys()))

tab_matchs, tab_joueurs, tab_fav, tab_sugg, tab_value = st.tabs(
    ["📅 Matchs du jour", "📊 Joueurs / tri", "⭐ Favoris", "🤖 Suggestions de paris", "💰 Value bet (tes cotes)"]
)

with tab_matchs:
    if games:
        st.dataframe(games_table(games), use_container_width=True, hide_index=True)
    else:
        st.info("Aucun match à cette date.")

if not teams:
    st.stop()

rows, logs = load_players(teams, top_k)

with tab_joueurs:
    df = build_df(rows, logs, n)
    if df.empty:
        st.warning("Pas de données.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        pos = c1.multiselect("Poste", ["C", "L", "R", "D"], default=[])
        eq = c2.multiselect("Équipe", sorted(df["Équipe"].unique()))
        cherche = c3.text_input("Recherche joueur")
        tri = c4.selectbox(
            "Trier par",
            [c for c in df.columns if c not in ("Joueur", "Équipe", "Pos")],
            index=list(df.columns).index(f"Buts L{n}") - 3,
        )
        if pos:
            df = df[df["Pos"].isin(pos)]
        if eq:
            df = df[df["Équipe"].isin(eq)]
        if cherche:
            df = df[df["Joueur"].str.contains(cherche, case=False)]
        if not toutes:
            df.insert(2, "Match du jour", df["Équipe"].map(lambda t: ("vs " if gmap[t][1] else "@ ") + gmap[t][0] if t in gmap else ""))
        df = df.sort_values(tri, ascending=False)
        st.caption("Clique sur un en-tête de colonne pour retrier. Séries = matchs consécutifs avec au moins 1 point.")
        st.dataframe(df, use_container_width=True, hide_index=True, height=600)

with tab_fav:
    favs = load_favs()
    noms = sorted(r["Joueur"] for r in rows)
    choix = st.multiselect("Mes joueurs favoris", noms, default=[f for f in favs if f in noms])
    if choix != favs:
        save_favs(choix)
    if choix:
        dff = build_df([r for r in rows if r["Joueur"] in choix], logs, n)
        st.dataframe(dff.sort_values(f"Pts L{n}", ascending=False), use_container_width=True, hide_index=True)
        pick = st.selectbox("Détail des derniers matchs", choix)
        pid = next(r["id"] for r in rows if r["Joueur"] == pick)
        lg = logs[pid][:n]
        det = pd.DataFrame(
            [
                {
                    "Date": x.get("gameDate"),
                    "Adversaire": ("vs " if x.get("homeRoadFlag") == "H" else "@ ") + x.get("opponentAbbrev", ""),
                    "Buts": x.get("goals", 0),
                    "Passes": x.get("assists", 0),
                    "Pts": x.get("points", 0),
                    "Tirs": x.get("shots", 0),
                    "TOI": x.get("toi", ""),
                }
                for x in lg
            ]
        )
        st.dataframe(det, use_container_width=True, hide_index=True)
    else:
        st.info("Choisis des joueurs : ils sont sauvegardés dans favoris_nhl.json.")

proj = projections(rows, logs, gmap) if gmap else pd.DataFrame()

with tab_sugg:
    if proj.empty:
        st.info("Pas de match ce jour-là, ou pas assez de données.")
    else:
        st.caption(
            "Modèle : forme pondérée (L5/L10/L15 + saison) × force défensive de l'adversaire × domicile/extérieur → "
            "probabilité (loi de Poisson). Compare la « cote juste » à la cote du bookmaker : "
            "s'il paye plus que la cote juste, il y a de la value."
        )
        marche = st.radio(
            "Marché",
            ["P(but) %", "P(passe) %", "P(1+ point) %", "P(3+ tirs) %"],
            horizontal=True,
        )
        top = proj.sort_values(marche, ascending=False).head(15)
        st.subheader(f"Top 15 : {marche}")
        st.dataframe(top, use_container_width=True, hide_index=True)

        st.subheader("🎯 Sélection du jour")
        b = proj.sort_values("P(but) %", ascending=False).iloc[0]
        p = proj.sort_values("P(1+ point) %", ascending=False).iloc[0]
        s = proj.sort_values("P(3+ tirs) %", ascending=False).iloc[0]
        st.markdown(
            f"- **Buteur** : {b['Joueur']} ({b['Équipe']} {b['Adversaire']}) : {b['P(but) %']} % → cote juste {b['Cote juste but']}\n"
            f"- **1+ point** : {p['Joueur']} ({p['Équipe']} {p['Adversaire']}) : {p['P(1+ point) %']} % → cote juste {p['Cote juste point']}\n"
            f"- **3+ tirs** : {s['Joueur']} ({s['Équipe']} {s['Adversaire']}) : {s['P(3+ tirs) %']} %"
        )

        st.subheader("Analyse rédigée par Claude (optionnel)")
        if st.button("Demander à Claude"):
            if not os.environ.get("ANTHROPIC_API_KEY"):
                st.error("Définis ANTHROPIC_API_KEY pour activer cette option.")
            else:
                try:
                    import anthropic

                    client = anthropic.Anthropic()
                    csv = proj.sort_values("P(but) %", ascending=False).head(25).to_csv(index=False)
                    msg = client.messages.create(
                        model="claude-sonnet-5-5",
                        max_tokens=1200,
                        messages=[
                            {
                                "role": "user",
                                "content": (
                                    "Voici les projections statistiques NHL du jour (probabilités calculées par un modèle "
                                    "de Poisson). Propose 3 à 5 paris pertinents (buteur, passeur, point, tirs), "
                                    "explique brièvement pourquoi, signale les risques et rappelle qu'aucun pari n'est "
                                    "garanti. Réponds en français.\n\n" + csv
                                ),
                            }
                        ],
                    )
                    st.markdown(msg.content[0].text)
                except Exception as e:
                    st.error(f"Erreur API : {e}")

with tab_value:
    if proj.empty:
        st.info("Pas de projections pour cette date.")
    else:
        st.caption("Entre les cotes de ton bookmaker : l'appli calcule l'espérance de gain (EV) par pari de 1 €.")
        marche_v = st.selectbox("Marché", ["But", "Passe", "1+ point", "3+ tirs"])
        col = {"But": "P(but) %", "Passe": "P(passe) %", "1+ point": "P(1+ point) %", "3+ tirs": "P(3+ tirs) %"}[marche_v]
        base = proj[["Joueur", "Équipe", "Adversaire", col]].sort_values(col, ascending=False).head(30).copy()
        base["Cote bookmaker"] = None
        edit = st.data_editor(base, use_container_width=True, hide_index=True, disabled=["Joueur", "Équipe", "Adversaire", col])
        e = edit.dropna(subset=["Cote bookmaker"]).copy()
        if not e.empty:
            e["EV par 1 €"] = (e[col] / 100 * e["Cote bookmaker"] - 1).round(3)
            e["Value ?"] = e["EV par 1 €"].map(lambda v: "✅" if v > 0.05 else ("➖" if v > 0 else "❌"))
            st.dataframe(e.sort_values("EV par 1 €", ascending=False), use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Outil statistique, pas une garantie de gain : les bookmakers intègrent une marge et le hockey est très aléatoire. "
    "Ne mise que ce que tu peux te permettre de perdre."
)
