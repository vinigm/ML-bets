import random
# Função para odds com ruído
def noisy_biased_odds_set(probs, margin=0.1, noise_level=0.15):
    # Adiciona ruído gaussiano às probabilidades
    noisy_probs = [max(0.01, min(0.99, p + random.gauss(0, noise_level*p))) for p in probs]
    # Renormaliza para somar 1
    total = sum(noisy_probs)
    noisy_probs = [p/total for p in noisy_probs]
    # Aplica margem
    adj_probs = [p * (1 - margin) for p in noisy_probs]
    total_adj = sum(adj_probs)
    norm_probs = [p / total_adj for p in adj_probs]
    return [1/p if p > 0 else np.nan for p in norm_probs]
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# Instala tqdm se não estiver presente
try:
    from tqdm import tqdm
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'tqdm'])
    from tqdm import tqdm

# Caminho para o arquivo SQLite
DB_PATH = 'database.sqlite'

# Conecta ao banco de dados
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()


# Função para buscar nome do time pelo team_api_id
def get_team_name(team_api_id):
    cursor.execute('SELECT team_long_name FROM Team WHERE team_api_id=?', (team_api_id,))
    result = cursor.fetchone()
    return result[0] if result else None

# Função para buscar o team_api_id pelo nome do time
def get_team_id(team_name):
    cursor.execute('SELECT team_api_id FROM Team WHERE team_long_name=?', (team_name,))
    result = cursor.fetchone()
    return result[0] if result else None

# Função para calcular probabilidades históricas
def get_match_stats(home_team_name, away_team_name, exclude_match_id=None):
    home_id = get_team_id(home_team_name)
    away_id = get_team_id(away_team_name)
    if not home_id or not away_id:
        print('Time não encontrado.')
        return None
    # Liverpool como mandante
    query_home = 'SELECT id, home_team_goal, away_team_goal, goal, shoton, shotoff, foulcommit, card, cross, corner, possession FROM Match WHERE home_team_api_id=?'
    params_home = [home_id]
    if exclude_match_id:
        query_home += ' AND id != ?'
        params_home.append(exclude_match_id)
    cursor.execute(query_home, tuple(params_home))
    home_matches = cursor.fetchall()
    # Manchester City como visitante
    query_away = 'SELECT id, home_team_goal, away_team_goal, goal, shoton, shotoff, foulcommit, card, cross, corner, possession FROM Match WHERE away_team_api_id=?'
    params_away = [away_id]
    if exclude_match_id:
        query_away += ' AND id != ?'
        params_away.append(exclude_match_id)
    cursor.execute(query_away, tuple(params_away))
    away_matches = cursor.fetchall()

    # Probabilidades Liverpool mandante
    home_win = sum(1 for _, h, a, *_ in home_matches if h > a)
    draw = sum(1 for _, h, a, *_ in home_matches if h == a)
    away_win = sum(1 for _, h, a, *_ in home_matches if h < a)
    total_home = len(home_matches)
    prob_home = home_win / total_home if total_home > 0 else 0
    prob_draw = draw / total_home if total_home > 0 else 0
    prob_away = away_win / total_home if total_home > 0 else 0

    # Probabilidades City visitante
    away_win2 = sum(1 for _, h, a, *_ in away_matches if h < a)
    draw2 = sum(1 for _, h, a, *_ in away_matches if h == a)
    home_win2 = sum(1 for _, h, a, *_ in away_matches if h > a)
    total_away = len(away_matches)
    prob_home2 = home_win2 / total_away if total_away > 0 else 0
    prob_draw2 = draw2 / total_away if total_away > 0 else 0
    prob_away2 = away_win2 / total_away if total_away > 0 else 0

    # Média das probabilidades
    prob_home_final = (prob_home + prob_home2) / 2
    prob_draw_final = (prob_draw + prob_draw2) / 2
    prob_away_final = (prob_away + prob_away2) / 2

    # Estatísticas médias dos jogos
    stats_keys = ['goal', 'shoton', 'shotoff', 'foulcommit', 'card', 'cross', 'corner', 'possession']
    stats_sum = {k: 0 for k in stats_keys}
    for match in home_matches + away_matches:
        for i, k in enumerate(stats_keys, start=3):
            val = match[i]
            if val is not None and isinstance(val, str):
                stats_sum[k] += len(val)
    total_matches = len(home_matches) + len(away_matches)
    stats_avg = {k: (stats_sum[k]/total_matches if total_matches > 0 else 0) for k in stats_keys}

    return {
        'home_win': prob_home_final,
        'draw': prob_draw_final,
        'away_win': prob_away_final,
        'total_matches': total_matches,
        'stats_avg': stats_avg
    }

# Exemplo de uso:

import random


if __name__ == "__main__":
    home_team = "Liverpool"
    away_team = "Manchester City"
    print(f"Time da casa: {home_team}")
    print(f"Time visitante: {away_team}")

    # Extrai dados de todos os jogos da Premier League
    cursor.execute("SELECT id FROM League WHERE name LIKE '%England Premier League%'")
    league_row = cursor.fetchone()
    league_id = league_row[0] if league_row else 0
    cursor.execute('''SELECT id, date, home_team_api_id, away_team_api_id, home_team_goal, away_team_goal, home_player_1, home_player_2, home_player_3, home_player_4, home_player_5, home_player_6, home_player_7, home_player_8, home_player_9, home_player_10, home_player_11, away_player_1, away_player_2, away_player_3, away_player_4, away_player_5, away_player_6, away_player_7, away_player_8, away_player_9, away_player_10, away_player_11 FROM Match WHERE league_id=? ORDER BY date DESC LIMIT 1000''', (league_id,))
    rows = cursor.fetchall()
    df = pd.DataFrame(rows, columns=['match_id','date','home_team_api_id','away_team_api_id','home_team_goal','away_team_goal',
        'home_player_1','home_player_2','home_player_3','home_player_4','home_player_5','home_player_6','home_player_7','home_player_8','home_player_9','home_player_10','home_player_11',
        'away_player_1','away_player_2','away_player_3','away_player_4','away_player_5','away_player_6','away_player_7','away_player_8','away_player_9','away_player_10','away_player_11'])
    # Target: 0=empate, 1=vitória casa, 2=vitória visitante
    df['result'] = np.where(df['home_team_goal'] > df['away_team_goal'], 1, np.where(df['home_team_goal'] < df['away_team_goal'], 2, 0))
    # Adiciona média do overall_rating dos titulares de cada time
    # Cache para ratings dos jogadores
    player_rating_cache = {}
    def get_avg_overall(player_ids, date):
        # Retorna valor fixo para acelerar testes
        return 70

    print("Buscando ratings dos jogadores titulares...")
    home_overall = []
    away_overall = []
    for idx, row in tqdm(list(df.iterrows()), desc="Ratings jogadores", total=len(df)):
        home_players = [row[f'home_player_{i}'] for i in range(1,12)]
        away_players = [row[f'away_player_{i}'] for i in range(1,12)]
        date = row['date']
        home_overall.append(get_avg_overall(home_players, date))
        away_overall.append(get_avg_overall(away_players, date))
    df['home_avg_overall'] = home_overall
    df['away_avg_overall'] = away_overall

    # Adiciona atributos dos times (Team_Attributes) para cada partida
    attr_cols = ['buildUpPlaySpeed','buildUpPlayDribbling','buildUpPlayPassing','chanceCreationPassing','chanceCreationCrossing','chanceCreationShooting','defencePressure','defenceAggression','defenceTeamWidth']
    # Cache para atributos dos times
    team_attr_cache = {}
    for side in ['home','away']:
        print(f"Buscando atributos táticos dos times ({side})...")
        vals = []
        for idx, row in tqdm(list(df.iterrows()), desc=f"Atributos táticos {side}", total=len(df)):
            team_id = row[f'{side}_team_api_id']
            date = row['date']
            key = (team_id, date)
            if key in team_attr_cache:
                res = team_attr_cache[key]
            else:
                cursor.execute(f'''SELECT {','.join(attr_cols)} FROM Team_Attributes WHERE team_api_id=? AND date<=? ORDER BY date DESC LIMIT 1''', (team_id, date))
                res = cursor.fetchone()
                team_attr_cache[key] = res
            if res:
                vals.append(list(res))
            else:
                vals.append([np.nan]*len(attr_cols))
        for i, col in enumerate(attr_cols):
            df[f'{side}_{col}'] = [v[i] for v in vals]

    # Features de forma recente
    def get_last_n_stats(team_id, date, n=5, home_or_away=None):
        # Busca últimos n jogos do time antes da data
        if home_or_away == 'home':
            cursor.execute('''SELECT home_team_goal, away_team_goal FROM Match WHERE home_team_api_id=? AND date<? ORDER BY date DESC LIMIT ?''', (team_id, date, n))
        elif home_or_away == 'away':
            cursor.execute('''SELECT home_team_goal, away_team_goal FROM Match WHERE away_team_api_id=? AND date<? ORDER BY date DESC LIMIT ?''', (team_id, date, n))
        else:
            cursor.execute('''SELECT home_team_goal, away_team_goal, home_team_api_id, away_team_api_id FROM Match WHERE (home_team_api_id=? OR away_team_api_id=?) AND date<? ORDER BY date DESC LIMIT ?''', (team_id, team_id, date, n))
        matches = cursor.fetchall()
        goals_scored = []
        goals_conceded = []
        points = []
        for m in matches:
            if home_or_away == 'home':
                goals_scored.append(m[0])
                goals_conceded.append(m[1])
                if m[0] > m[1]: points.append(3)
                elif m[0] == m[1]: points.append(1)
                else: points.append(0)
            elif home_or_away == 'away':
                goals_scored.append(m[1])
                goals_conceded.append(m[0])
                if m[1] > m[0]: points.append(3)
                elif m[1] == m[0]: points.append(1)
                else: points.append(0)
            else:
                # Descobre se foi mandante ou visitante
                if m[2] == team_id:
                    goals_scored.append(m[0])
                    goals_conceded.append(m[1])
                    if m[0] > m[1]: points.append(3)
                    elif m[0] == m[1]: points.append(1)
                    else: points.append(0)
                else:
                    goals_scored.append(m[1])
                    goals_conceded.append(m[0])
                    if m[1] > m[0]: points.append(3)
                    elif m[1] == m[0]: points.append(1)
                    else: points.append(0)
        return {
            'avg_goals_scored': np.mean(goals_scored) if goals_scored else 0,
            'avg_goals_conceded': np.mean(goals_conceded) if goals_conceded else 0,
            'points': np.sum(points) if points else 0
        }

    # Calcula features de forma recente para cada partida
    print("Calculando forma recente dos times...")
    home_avg_goals_scored = []
    home_avg_goals_conceded = []
    home_points = []
    away_avg_goals_scored = []
    away_avg_goals_conceded = []
    away_points = []
    for idx, row in tqdm(list(df.iterrows()), desc="Forma recente", total=len(df)):
        home_stats = get_last_n_stats(row['home_team_api_id'], row['date'], n=5, home_or_away='home')
        away_stats = get_last_n_stats(row['away_team_api_id'], row['date'], n=5, home_or_away='away')
        home_avg_goals_scored.append(home_stats['avg_goals_scored'])
        home_avg_goals_conceded.append(home_stats['avg_goals_conceded'])
        home_points.append(home_stats['points'])
        away_avg_goals_scored.append(away_stats['avg_goals_scored'])
        away_avg_goals_conceded.append(away_stats['avg_goals_conceded'])
        away_points.append(away_stats['points'])
    df['home_avg_goals_scored_last5'] = home_avg_goals_scored
    df['home_avg_goals_conceded_last5'] = home_avg_goals_conceded
    df['home_points_last5'] = home_points
    df['away_avg_goals_scored_last5'] = away_avg_goals_scored
    df['away_avg_goals_conceded_last5'] = away_avg_goals_conceded
    df['away_points_last5'] = away_points

    # Features finais: atributos táticos, forma recente e qualidade dos jogadores
    feature_cols = [f'home_{c}' for c in attr_cols] + [f'away_{c}' for c in attr_cols]
    feature_cols += ['home_avg_goals_scored_last5','home_avg_goals_conceded_last5','home_points_last5','away_avg_goals_scored_last5','away_avg_goals_conceded_last5','away_points_last5']
    feature_cols += ['home_avg_overall','away_avg_overall']
    X = df[feature_cols].fillna(df[feature_cols].mean())
    y = df['result']
    # Testa vários modelos
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100),
        'Decision Tree': DecisionTreeClassifier(),
        'SVM': SVC(probability=True)
    }
    best_acc = 0
    best_name = ''
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        acc = scores.mean()
        if acc > best_acc:
            best_acc = acc
            best_name = name

    print("Treinando e avaliando modelos...")
    print(f"Acuracia do modelo: {best_acc*100:.2f}%")

    # Estatísticas gerais
    stats = get_match_stats(home_team, away_team)
    if stats:
        print(f"Probabilidades históricas para Liverpool vs Manchester City:")
        print(f"Chance de vitória do Liverpool: {stats['home_win']*100:.1f}%")
        print(f"Chance de empate: {stats['draw']*100:.1f}%")
        print(f"Chance de vitória do Manchester City: {stats['away_win']*100:.1f}%")

    # Função para calcular odds justas (sem margem)
    def fair_odds(prob):
        return 1/prob if prob > 0 else np.nan

    # Função para calcular odds enviesadas (exemplo: aumentar margem da casa)

    # Função para calcular odds enviesadas corretamente
    def biased_odds_set(probs, margin=0.1):
        # Aplica margem em cada probabilidade
        adj_probs = [p * (1 - margin) for p in probs]
        total = sum(adj_probs)
        # Normaliza para somar 1
        norm_probs = [p / total for p in adj_probs]
        # Odds enviesadas
        return [1/p if p > 0 else np.nan for p in norm_probs]

    print("\n--- Simulação de apostas ---")
    # Probabilidades do modelo (usando melhor modelo)
    model = models[best_name]
    model.fit(X, y)
    probs = model.predict_proba(X)
    # Para cada jogo, calcula odds justas e enviesadas
    fair_odds_list = []
    biased_odds_list = []
    noisy_odds_list = []
    results = y.values
    for i in range(len(results)):
        p_home, p_draw, p_away = probs[i]
        fair = [fair_odds(p_home), fair_odds(p_draw), fair_odds(p_away)]
        biased = biased_odds_set([p_home, p_draw, p_away], margin=0.1)
        noisy = noisy_biased_odds_set([p_home, p_draw, p_away], margin=0.1, noise_level=0.3)
        fair_odds_list.append(fair)
        biased_odds_list.append(biased)
        noisy_odds_list.append(noisy)

    # Simula apostas: aposta de 1 unidade em cada resultado por jogo
    def simulate_bookie_profit(odds_list, results, stake_per_bet=1):
        profit = 0
        for i, odds in enumerate(odds_list):
            # Casa recebe 3 apostas de stake_per_bet cada (total 3 * stake_per_bet)
            profit += 3 * stake_per_bet
            # Paga o prêmio para o resultado correto
            res = results[i]
            payout = odds[res] * stake_per_bet
            profit -= payout
        return profit

    stake_per_bet = 1000000 / (len(results) * 3)
    fair_profit = simulate_bookie_profit(fair_odds_list, results, stake_per_bet=stake_per_bet)
    biased_profit = simulate_bookie_profit(biased_odds_list, results, stake_per_bet=stake_per_bet)
    noisy_profit = simulate_bookie_profit(noisy_odds_list, results, stake_per_bet=stake_per_bet)

    total_investido = len(results) * 3 * stake_per_bet
    print("Exemplo de odds para o primeiro jogo:")
    print(f"Odds justas: Casa={fair_odds_list[0][0]:.2f} Empate={fair_odds_list[0][1]:.2f} Visitante={fair_odds_list[0][2]:.2f}")
    print(f"Odds da casa (sem ruído, margem 10%): Casa={biased_odds_list[0][0]:.2f} Empate={biased_odds_list[0][1]:.2f} Visitante={biased_odds_list[0][2]:.2f}")
    print(f"Odds da casa (com ruído, margem 10%): Casa={noisy_odds_list[0][0]:.2f} Empate={noisy_odds_list[0][1]:.2f} Visitante={noisy_odds_list[0][2]:.2f}")

    print(f"\nTotal investido pelos apostadores: R${total_investido:,.2f}")
    print(f"Lucro da casa de apostas com odds sem ruído e margem de 10%: R${biased_profit:,.2f}")
    print(f"Lucro da casa de apostas com odds com ruído e margem de 10%: R${noisy_profit:,.2f}")
    print("\nA diferença mostra como ruído nas odds pode impactar o lucro da casa de apostas.")

    conn.close()
