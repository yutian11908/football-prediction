import os
import json
import requests
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 球队名称中英文映射
TEAM_NAME_MAP = {
    "Manchester United": "曼联",
    "Liverpool": "利物浦",
    "Arsenal": "阿森纳",
    "Chelsea": "切尔西",
    "Manchester City": "曼城",
    "Tottenham Hotspur": "热刺",
    "Newcastle United": "纽卡斯尔联",
    "Aston Villa": "阿斯顿维拉",
    "Brighton & Hove Albion": "布莱顿",
    "West Ham United": "西汉姆联",
    "Crystal Palace": "水晶宫",
    "Brentford": "布伦特福德",
    "Wolverhampton Wanderers": "狼队",
    "Everton": "埃弗顿",
    "Nottingham Forest": "诺丁汉森林",
    "Fulham": "富勒姆",
    "Bournemouth": "伯恩茅斯",
    "Burnley": "伯恩利",
    "Leeds United": "利兹联",
    "Leicester City": "莱斯特城",
    "Southampton": "南安普顿",
    "Watford": "沃特福德",
    "Norwich City": "诺维奇",
    "West Bromwich Albion": "西布朗",
    "Sheffield United": "谢菲尔德联",
    "Luton Town": "卢顿",
    "Ipswich Town": "伊普斯维奇"
}

# 数据存储目录
DATA_DIR = "./data"
MODEL_DIR = "./models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 要下载的赛季列表
SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]

def download_season_data(season):
    """下载单个赛季的英超数据"""
    url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
    local_file = os.path.join(DATA_DIR, f"{season}.json")
    
    if os.path.exists(local_file):
        print(f"赛季 {season} 数据已存在，跳过下载")
        with open(local_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    print(f"正在下载赛季 {season} 数据...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        with open(local_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return data
    except Exception as e:
        print(f"下载赛季 {season} 数据失败: {e}")
        return None

def load_all_data():
    """加载所有赛季的数据，整理成DataFrame"""
    all_matches = []
    
    for season in SEASONS:
        season_data = download_season_data(season)
        if not season_data:
            continue
        
        for match in season_data.get('matches', []):
            # 提取比赛信息
            date = match.get('date')
            home_team_en = match.get('team1', {}).get('name', '')
            away_team_en = match.get('team2', {}).get('name', '')
            home_score = match.get('score', {}).get('ft', [None, None])[0]
            away_score = match.get('score', {}).get('ft', [None, None])[1]
            
            # 跳过未完成的比赛
            if home_score is None or away_score is None:
                continue
            
            # 转换球队名称为中文
            home_team = TEAM_NAME_MAP.get(home_team_en, home_team_en)
            away_team = TEAM_NAME_MAP.get(away_team_en, away_team_en)
            
            # 计算比赛结果: 1=主队胜, 0=平, -1=客队胜
            if home_score > away_score:
                result = 1
            elif home_score == away_score:
                result = 0
            else:
                result = -1
            
            all_matches.append({
                'date': pd.to_datetime(date),
                'home_team': home_team,
                'away_team': away_team,
                'home_score': int(home_score),
                'away_score': int(away_score),
                'result': result
            })
    
    # 转换为DataFrame并按日期排序
    df = pd.DataFrame(all_matches)
    df = df.sort_values('date').reset_index(drop=True)
    return df

def extract_features_for_match(match_idx, df):
    """为单个比赛提取特征（基于该比赛之前的历史数据）"""
    match = df.iloc[match_idx]
    home_team = match['home_team']
    away_team = match['away_team']
    
    # 只使用该比赛之前的数据
    past_matches = df.iloc[:match_idx]
    
    # 1. 主队近5个主场比赛
    home_home_matches = past_matches[
        (past_matches['home_team'] == home_team)
    ].tail(5)
    
    hh_wins = len(home_home_matches[home_home_matches['result'] == 1])
    hh_draws = len(home_home_matches[home_home_matches['result'] == 0])
    hh_losses = len(home_home_matches[home_home_matches['result'] == -1])
    hh_goals_for = home_home_matches['home_score'].sum()
    hh_goals_against = home_home_matches['away_score'].sum()
    
    # 2. 客队近5个客场比赛
    away_away_matches = past_matches[
        (past_matches['away_team'] == away_team)
    ].tail(5)
    
    aa_wins = len(away_away_matches[away_away_matches['result'] == -1])
    aa_draws = len(away_away_matches[away_away_matches['result'] == 0])
    aa_losses = len(away_away_matches[away_away_matches['result'] == 1])
    aa_goals_for = away_away_matches['away_score'].sum()
    aa_goals_against = away_away_matches['home_score'].sum()
    
    # 3. 两队历史交锋近5场
    head2head = past_matches[
        ((past_matches['home_team'] == home_team) & (past_matches['away_team'] == away_team)) |
        ((past_matches['home_team'] == away_team) & (past_matches['away_team'] == home_team))
    ].tail(5)
    
    h2h_home_wins = 0
    h2h_draws = 0
    h2h_away_wins = 0
    h2h_goals_for = 0
    h2h_goals_against = 0
    
    for _, h2h_match in head2head.iterrows():
        if h2h_match['home_team'] == home_team:
            h2h_goals_for += h2h_match['home_score']
            h2h_goals_against += h2h_match['away_score']
            if h2h_match['result'] == 1:
                h2h_home_wins += 1
            elif h2h_match['result'] == 0:
                h2h_draws += 1
            else:
                h2h_away_wins += 1
        else:
            h2h_goals_for += h2h_match['away_score']
            h2h_goals_against += h2h_match['home_score']
            if h2h_match['result'] == -1:
                h2h_home_wins += 1
            elif h2h_match['result'] == 0:
                h2h_draws += 1
            else:
                h2h_away_wins += 1
    
    # 组合特征
    features = [
        hh_wins, hh_draws, hh_losses, hh_goals_for, hh_goals_against,
        aa_wins, aa_draws, aa_losses, aa_goals_for, aa_goals_against,
        h2h_home_wins, h2h_draws, h2h_away_wins, h2h_goals_for, h2h_goals_against
    ]
    
    return features

def prepare_training_data(df):
    """准备训练数据"""
    X = []
    y = []
    
    # 跳过前10场比赛，因为需要足够的历史数据来提取特征
    for i in range(10, len(df)):
        try:
            features = extract_features_for_match(i, df)
            X.append(features)
            y.append(df.iloc[i]['result'])
        except Exception as e:
            print(f"处理比赛 {i} 时出错: {e}")
            continue
    
    return np.array(X), np.array(y)

def train_model(X, y):
    """训练模型"""
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 拆分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    # 训练随机森林模型
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 评估模型
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"模型准确率: {accuracy:.2f}")
    
    # 保存模型和标准化器
    joblib.dump(model, os.path.join(MODEL_DIR, 'model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
    
    return model, scaler, accuracy

def load_or_train_model(df):
    """加载已有模型或训练新模型"""
    model_path = os.path.join(MODEL_DIR, 'model.joblib')
    scaler_path = os.path.join(MODEL_DIR, 'scaler.joblib')
    
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        # 重新计算准确率（简化）
        X, y = prepare_training_data(df)
        X_scaled = scaler.transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        return model, scaler, accuracy
    else:
        X, y = prepare_training_data(df)
        if len(X) == 0:
            raise Exception("训练数据不足")
        return train_model(X, y)

def predict_match(home_team, away_team, df, model, scaler):
    """预测单场比赛结果"""
    # 提取特征，使用所有历史数据
    past_matches = df.copy()
    
    # 1. 主队近5个主场比赛
    home_home_matches = past_matches[
        (past_matches['home_team'] == home_team)
    ].tail(5)
    
    hh_wins = len(home_home_matches[home_home_matches['result'] == 1])
    hh_draws = len(home_home_matches[home_home_matches['result'] == 0])
    hh_losses = len(home_home_matches[home_home_matches['result'] == -1])
    hh_goals_for = home_home_matches['home_score'].sum()
    hh_goals_against = home_home_matches['away_score'].sum()
    
    # 2. 客队近5个客场比赛
    away_away_matches = past_matches[
        (past_matches['away_team'] == away_team)
    ].tail(5)
    
    aa_wins = len(away_away_matches[away_away_matches['result'] == -1])
    aa_draws = len(away_away_matches[away_away_matches['result'] == 0])
    aa_losses = len(away_away_matches[away_away_matches['result'] == 1])
    aa_goals_for = away_away_matches['away_score'].sum()
    aa_goals_against = away_away_matches['home_score'].sum()
    
    # 3. 两队历史交锋近5场
    head2head = past_matches[
        ((past_matches['home_team'] == home_team) & (past_matches['away_team'] == away_team)) |
        ((past_matches['home_team'] == away_team) & (past_matches['away_team'] == home_team))
    ].tail(5)
    
    h2h_home_wins = 0
    h2h_draws = 0
    h2h_away_wins = 0
    h2h_goals_for = 0
    h2h_goals_against = 0
    
    for _, h2h_match in head2head.iterrows():
        if h2h_match['home_team'] == home_team:
            h2h_goals_for += h2h_match['home_score']
            h2h_goals_against += h2h_match['away_score']
            if h2h_match['result'] == 1:
                h2h_home_wins += 1
            elif h2h_match['result'] == 0:
                h2h_draws += 1
            else:
                h2h_away_wins += 1
        else:
            h2h_goals_for += h2h_match['away_score']
            h2h_goals_against += h2h_match['home_score']
            if h2h_match['result'] == -1:
                h2h_home_wins += 1
            elif h2h_match['result'] == 0:
                h2h_draws += 1
            else:
                h2h_away_wins += 1
    
    # 组合特征
    features = np.array([[
        hh_wins, hh_draws, hh_losses, hh_goals_for, hh_goals_against,
        aa_wins, aa_draws, aa_losses, aa_goals_for, aa_goals_against,
        h2h_home_wins, h2h_draws, h2h_away_wins, h2h_goals_for, h2h_goals_against
    ]])
    
    # 标准化
    features_scaled = scaler.transform(features)
    
    # 预测
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    # 整理结果
    classes = model.classes_
    prob_dict = {cls: prob for cls, prob in zip(classes, probabilities)}
    
    home_win_prob = prob_dict.get(1, 0) * 100
    draw_prob = prob_dict.get(0, 0) * 100
    away_win_prob = prob_dict.get(-1, 0) * 100
    
    result_map = {1: f"{home_team} 胜", 0: "平局", -1: f"{away_team} 胜"}
    predicted_result = result_map[prediction]
    
    return {
        'predicted_result': predicted_result,
        'home_win_prob': home_win_prob,
        'draw_prob': draw_prob,
        'away_win_prob': away_win_prob,
        'features': {
            '主队近5主场': f'{hh_wins}胜 {hh_draws}平 {hh_losses}负, 进{hh_goals_for}失{hh_goals_against}',
            '客队近5客场': f'{aa_wins}胜 {aa_draws}平 {aa_losses}负, 进{aa_goals_for}失{aa_goals_against}',
            '历史交锋近5场': f'{home_team}{h2h_home_wins}胜 平{h2h_draws}场 {away_team}{h2h_away_wins}胜'
        }
    }

def main():
    st.set_page_config(
        page_title="体彩足球比赛结果预测工具",
        page_icon="⚽",
        layout="wide"
    )
    
    st.title("⚽ 体彩足球比赛结果预测工具")
    st.markdown("基于历史比赛数据与机器学习的足球赛果概率分析工具")
    
    # 加载数据
    with st.spinner("正在加载比赛数据..."):
        df = load_all_data()
    
    if df.empty:
        st.error("数据加载失败，请检查网络连接后重试")
        return
    
    # 加载/训练模型
    with st.spinner("正在初始化预测模型..."):
        try:
            model, scaler, accuracy = load_or_train_model(df)
        except Exception as e:
            st.error(f"模型初始化失败: {e}")
            return
    
    # 侧边栏导航
    page = st.sidebar.radio(
        "功能导航",
        ["数据概览", "比赛预测"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**模型信息**")
    st.sidebar.markdown(f"测试集准确率: {accuracy:.2%}")
    st.sidebar.markdown(f"训练数据量: {len(df)} 场比赛")
    st.sidebar.markdown("---")
    st.sidebar.markdown("⚠️ 提示：本工具仅用于数据分析，预测结果仅供参考，不构成任何投注建议，请理性购彩！")
    
    if page == "数据概览":
        st.header("📊 英超联赛数据概览")
        
        # 球队统计
        st.subheader("球队赛季统计")
        team_stats = []
        teams = sorted(df['home_team'].unique())
        
        for team in teams:
            # 所有比赛
            home_matches = df[df['home_team'] == team]
            away_matches = df[df['away_team'] == team]
            
            total_matches = len(home_matches) + len(away_matches)
            if total_matches == 0:
                continue
            
            wins = len(home_matches[home_matches['result'] == 1]) + len(away_matches[away_matches['result'] == -1])
            draws = len(home_matches[home_matches['result'] == 0]) + len(away_matches[away_matches['result'] == 0])
            losses = total_matches - wins - draws
            
            goals_for = home_matches['home_score'].sum() + away_matches['away_score'].sum()
            goals_against = home_matches['away_score'].sum() + away_matches['home_score'].sum()
            
            points = wins * 3 + draws
            win_rate = wins / total_matches
            
            team_stats.append({
                '球队': team,
                '场次': total_matches,
                '胜': wins,
                '平': draws,
                '负': losses,
                '积分': points,
                '胜率': f"{win_rate:.1%}",
                '进球': goals_for,
                '失球': goals_against,
                '净胜球': goals_for - goals_against
            })
        
        team_df = pd.DataFrame(team_stats).sort_values('积分', ascending=False)
        st.dataframe(team_df, use_container_width=True, hide_index=True)
        
        # 进球分布
        st.subheader("进球数分布")
        col1, col2 = st.columns(2)
        
        with col1:
            # 主队进球分布
            fig = px.histogram(df, x='home_score', title='主队进球数分布',
                              labels={'home_score': '进球数', 'count': '场次'},
                              color_discrete_sequence=['#1f77b4'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # 客队进球分布
            fig = px.histogram(df, x='away_score', title='客队进球数分布',
                              labels={'away_score': '进球数', 'count': '场次'},
                              color_discrete_sequence=['#ff7f0e'])
            st.plotly_chart(fig, use_container_width=True)
        
        # 赛果分布
        st.subheader("比赛结果分布")
        result_counts = df['result'].value_counts()
        result_labels = ['主队胜', '平局', '客队胜']
        result_values = [result_counts.get(1,0), result_counts.get(0,0), result_counts.get(-1,0)]
        
        fig = px.pie(values=result_values, names=result_labels, 
                     title='赛果分布占比',
                     color_discrete_map={'主队胜': '#2ecc71', '平局': '#f1c40f', '客队胜': '#e74c3c'})
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "比赛预测":
        st.header("🔮 比赛结果预测")
        
        # 获取球队列表
        teams = sorted(df['home_team'].unique())
        
        col1, col2 = st.columns(2)
        with col1:
            home_team = st.selectbox("选择主队", teams, index=0)
        
        with col2:
            # 默认选第二个球队
            away_idx = 1 if len(teams) > 1 else 0
            away_team = st.selectbox("选择客队", teams, index=away_idx)
        
        if home_team == away_team:
            st.warning("主队和客队不能相同，请选择不同的球队")
            return
        
        if st.button("开始预测", type="primary"):
            with st.spinner("正在分析比赛数据..."):
                try:
                    result = predict_match(home_team, away_team, df, model, scaler)
                    
                    # 显示预测结果
                    st.success("预测完成！")
                    
                    st.subheader("预测结果")
                    
                    # 概率可视化
                    prob_data = {
                        '结果': [f'{home_team} 胜', '平局', f'{away_team} 胜'],
                        '概率': [result['home_win_prob'], result['draw_prob'], result['away_win_prob']],
                        '颜色': ['#2ecc71', '#f1c40f', '#e74c3c']
                    }
                    
                    fig = go.Figure()
                    for i, (res, prob, color) in enumerate(zip(prob_data['结果'], prob_data['概率'], prob_data['颜色'])):
                        fig.add_trace(go.Bar(
                            x=[res],
                            y=[prob],
                            name=res,
                            marker_color=color,
                            text=[f"{prob:.1f}%"],
                            textposition='auto'
                        ))
                    
                    fig.update_layout(
                        title="赛果概率预测",
                        yaxis_title="概率 (%)",
                        showlegend=False,
                        yaxis_range=[0, 100]
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 最可能的结果
                    st.info(f"**模型预测最可能的结果**: {result['predicted_result']}")
                    
                    # 特征详情
                    st.subheader("分析依据")
                    for key, value in result['features'].items():
                        st.markdown(f"- **{key}**: {value}")
                    
                except Exception as e:
                    st.error(f"预测失败: {e}")
        
        st.markdown("---")
        st.warning("""
        ⚠️ 重要提示：
        本预测仅基于历史比赛数据的统计分析，足球比赛存在大量不确定因素（如伤病、红黄牌、天气、临场状态等），
        预测结果仅供参考，不构成任何投注建议，请理性购彩，量力而行！
        """)

if __name__ == "__main__":
    main()
