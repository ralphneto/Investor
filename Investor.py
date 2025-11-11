#1) Importações e configuração
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple

# Dados
import yfinance as yf  # se usar yfinance
from pathlib import Path

# Otimização de portfólio
from pypfopt import EfficientFrontier, risk_models, expected_returns

# Paper trading (Alpaca)
#from alpaca_trade_api import REST

import os
import time

# Configurações (ajuste conforme o seu ambiente)
ASSETS: List[str] = ["AAPL", "MSFT", "GOOGL"]  # ou columnas do seu CSV
DATA_SOURCE = "yfinance"  # ou "csv"
CSV_PATH = "dados/portfolio_dataset.csv"  # se DATA_SOURCE == "csv"

START_DATE = "2019-01-01"
END_DATE = "2025-10-31"

IN_SAMPLE_DAYS = 504     # 2 anos aproximadamente
VAL_DAYS = 126            # 6 meses de validação
REBALANCE_STEP = 30         # p.ex., slide de 1 mês para walk-forward
INITIAL_CAPITAL = 100000.0
REBALANCE_FREQ = "M"          # ou usar o tamanho do val_window

# Alpaca (paper trading)
# Defina as variáveis de ambiente com suas credenciais
# export ALPACA_API_KEY=...
# export ALPACA_API_SECRET=...
ALPACA_BASE_URL = "https://paper-api.alpaca.markets"

# Seleção de forma de dados
USE_LOCAL_CSV = (DATA_SOURCE == "csv")

#2) Carregar dados (suporta dataset específico ou várias ações via API)
def load_data(assets: List[str], data_source: str, start_date: str, end_date: str,
              csv_path: str = None) -> pd.DataFrame:
    if data_source == "yfinance":
        # Puxa dados ajustados para várias ações
        data = yf.download(assets, start=start_date, end=end_date, progress=False)
        # Se apenas um ativo, retorna DataFrame simples
        if len(assets) == 1:
            prices = data['Adj Close'].to_frame(name=assets[0])
        else:
            prices = data['Adj Close']
        prices = prices.dropna(how="all")
        return prices
    elif data_source == "csv":
        if csv_path is None:
            raise ValueError("csv_path deve ser especificado quando data_source == 'csv'")
        df = pd.read_csv(csv_path, parse_dates=['Date'])
        df = df.sort_values('Date')
        df = df.set_index('Date')
        # Filtra apenas os ativos desejados
        prices = df[assets].dropna()
        return prices
    else:
        raise ValueError("data_source não suportado")

#Exemplo de uso:
# preços no formato DataFrame com índice Date e colunas correspondentes aos ativos
prices_df = load_data(ASSETS, DATA_SOURCE, START_DATE, END_DATE, CSV_PATH if USE_LOCAL_CSV else None)

#Observação: se usar yfinance, o DataFrame retornado tipicamente tem MultiIndex de 
# colunas (ou MultiIndex para cada ticker). Ajuste conforme o formato que a sua versão 
# de PyPortfolioOpt espera (tipicamente um DataFrame com cada coluna representando um 
# ativo e o index sendo as datas).

#3) Geração de janelas walk-forward (validação)
def generate_walk_forward_sets(prices: pd.DataFrame, in_sample_days: int, val_days: int,
                               step: int) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Gera pares (train, validation) para walk-forward.
    train: In-sample (treino)
    val: out-of-sample (validação)
    """
    prices = prices.sort_index()
    n = len(prices)
    windows = []
    start = 0
    while True:
        train_end = start + in_sample_days
        val_end = train_end + val_days
        if val_end > n:
            break
        train_slice = prices.iloc[start:train_end]
        val_slice = prices.iloc[train_end:val_end]
        windows.append((train_slice, val_slice))
        start += step
    return windows

#4) Otimização de portfólio (mean-variance)

def optimize_weights(train_prices: pd.DataFrame) -> Dict[str, float]:
    """
    Retorna pesos otimizados usando Max Sharpe via PyPortfolioOpt.
    train_prices: preços de treino (colunas = ativos)
    """
    mu = expected_returns.mean_historical_return(train_prices)
    S = risk_models.sample_cov(train_prices)
    ef = EfficientFrontier(mu, S)
    try:
        weights = ef.max_sharpe()
        weights = ef.clean_weights()
    except Exception as e:
        print(f"Falha na otimização: {e}. Usando pesos iguais.")
        n = len(train_prices.columns)
        weights = {col: 1.0 / n for col in train_prices.columns}
    return weights

#Observação: certifique-se de que train_prices não tenha NaNs. Preencha ou remova dados 
# faltantes antes de otimizar.

#5) Backtest walk-forward simples (rebalanceamento no fim de cada janela)
def backtest_walk_forward(prices: pd.DataFrame, in_sample_days: int, val_days: int, step: int) -> Tuple[float, pd.Series]:
    """
    Executa walk-forward simples, rebalanceando ao final de cada janela de validação.
    Retorna capital final e série de valor do portfólio ao longo do tempo (apenas para fins ilustrativos).
    """
    windows = generate_walk_forward_sets(prices, in_sample_days, val_days, step)
    capital = INITIAL_CAPITAL
    portfolio_values = [capital]
    index_vals = []

    for train_slice, val_slice in windows:
        weights = optimize_weights(train_slice)

        # Converte pesos para vetor na mesma ordem de colunas de val_slice
        assets_order = list(val_slice.columns)
        w_vec = np.array([weights.get(a, 0.0) for a in assets_order])
        if w_vec.sum() <= 0:
            w_vec = np.ones(len(assets_order)) / len(assets_order)
        w_vec = w_vec / w_vec.sum()

        # Retornos diários para a janela de validação
        daily_ret = val_slice.pct_change().dropna()
        for t in range(len(daily_ret)):
            ret_today = float(np.dot(daily_ret.iloc[t].values, w_vec))
            capital *= (1.0 + ret_today)
            portfolio_values.append(capital)
            index_vals.append(daily_ret.index[t])

    final_value = capital
    # Retorna o valor final e a série de valor ao longo do tempo
    return final_value, pd.Series(portfolio_values, index=index_vals)

#Observação: esse backtest é simples e assume rebalanceamento apenas no final de cada 
# janela. Ajuste conforme seu fluxo (rebalancear com mais frequência, simulação de 
# transações, com comissões, slippage etc.).

#6) Integração com Alpaca para paper trading em tempo real
#- Esta parte opera em tempo real. Abaixo um esqueleto básico para alinhar com weights atuais (obtidos a partir da janela mais recente de treino) e rebalancear posições via API.

#Antes de usar, configure suas credenciais:
os.environ["ALPACA_API_KEY"]="<sua_key>"
os.environ["ALPACA_API_SECRET"]="<seu_secret>"

def create_alpaca_client():
    api = REST(
        base_url=ALPACA_BASE_URL,
        key_id=os.environ.get("ALPACA_API_KEY"),
        secret_key=os.environ.get("ALPACA_API_SECRET"),
        api_version="v2"
    )
    return api

def get_current_positions(api: REST) -> Dict[str, int]:
    positions = api.list_positions()
    pos = {p.symbol: int(float(p.qty)) for p in positions}
    return pos

def get_latest_price(api: REST, symbol: str) -> float:
    # Usa o último trade como referência de preço
    last_trade = api.get_last_trade(symbol)
    return float(last_trade.price)

def rebalance_to_target(api: REST, target_weights: Dict[str, float], assets: List[str]):
    """
    Alinha a carteira aos pesos-alvo usando o valor total da conta.
    """
    # Valor total estimado (cash + valorização de posições)
    account = api.get_account()
    buying_power = float(account.buying_power)
    # Pega posições atuais
    current_positions = get_current_positions(api)
    # Preços atuais
    prices = {s: get_latest_price(api, s) for s in assets}

    # Valor total aproximado da carteira (considerando só ações)
    total_value = buying_power
    for s, qty in current_positions.items():
        total_value += qty * prices.get(s, 0.0)

    # Ordens para cada ativo
    for s in assets:
        w = target_weights.get(s, 0.0)
        if w <= 0:
            # se não estiver em alvo, vender posição existente
            if s in current_positions and current_positions[s] != 0:
                qty = abs(current_positions[s])
                api.submit_order(symbol=s, qty=qty, side="sell", type="market", time_in_force="gtc")
            continue
        target_value = total_value * w
        price = prices[s]
        target_shares = int(target_value // price)  # floor
        current_qty = current_positions.get(s, 0)
        delta = target_shares - current_qty
        if delta != 0:
            side = "buy" if delta > 0 else "sell"
            api.submit_order(symbol=s, qty=abs(delta), side=side, type="market", time_in_force="gtc")

def paper_trading_loop(assets: List[str], weights_provider, interval_seconds: int = 60):
    """
    loop simples para paper trading:
    - weights_provider(): função que retorna o dicionário de weights alvo para os ativos
    - interval_seconds: intervalo entre atualizações
    """
    api = create_alpaca_client()

    while True:
        try:
            target_weights = weights_provider()  # deve retornar dict {symbol: weight}
            rebalance_to_target(api, target_weights, assets)
        except Exception as e:
            print("Erro no loop de paper trading:", e)
        time.sleep(interval_seconds)

#Exemplo de weights_provider:
#- Você pode definir uma função que retorna os pesos calculados na última janela de treino. Por exemplo:

def pesos_da_ultima_janela() -> Dict[str, float]:
    # Aqui você integraria com o seu fluxo de treino/validacao
    # Por enquanto, exemplo estático (substitua pelo resultado da otimização da última janela)
    return {"AAPL": 0.34, "MSFT": 0.33, "GOOGL": 0.33}

#Observações importantes sobre Alpaca:
#- Use apenas a modo paper trading para testar. A base URL é https://paper-api.alpaca.markets 
#  (ou config base_url conforme a sua região).
#- Gere as ordens com janela de tempo segura para evitar excesso de ordens e respeite a 
#  liquidez (ordens de mercado podem causar slippage).
#- Monitore limites de taxa da API e tratativas de erros de rede no loop.

#7) Uso prático (fluxo recomendado)
#- Passo 1: escolha o modo de dados
#  - Caso A: usar dataset CSV local
#  - Caso B: usar dados via yfinance (ou outra API)
#- Passo 2: carregar dados com load_data(...)
#- Passo 3: gerar janelas walk-forward com generate_walk_forward_sets(...)
#- Passo 4: rodar a simulação de backtest walk-forward com backtest_walk_forward(...)
#- Passo 5: decida se quer apenas relatar o desempenho do backtest ou partir para paper trading
#- Passo 6: se for para paper trading, implemente paper_trading_loop com um weights_provider que retorna os pesos da última janela otimizada (ou compute weights e exponha como uma função)
#- Passo 7: rode o loop de paper trading em ambiente de teste, monitorando logs e ajustes de risco (risk controls, limites de drawdown, etc.)

#Exemplo de uso simplificado (pseudo-fluxo)
# 1) carregar dados
prices_df = load_data(ASSETS, DATA_SOURCE, START_DATE, END_DATE, CSV_PATH if DATA_SOURCE == "csv" else None)

# 2) gerar janelas walk-forward
windows = generate_walk_forward_sets(prices_df, IN_SAMPLE_DAYS, VAL_DAYS, REBALANCE_STEP)

# 3) backtest walk-forward (valor final aproximado)
final_value, value_series = backtest_walk_forward(prices_df, IN_SAMPLE_DAYS, VAL_DAYS, REBALANCE_STEP)
print("Valor final do portfólio na simulação Walk-Forward:", final_value)

# 4) para paper trading, implemente uma função weights_provider que retorne pesos com base 
# na última janela
def weights_provider():
    # Aqui você retornaria o resultado da otimização da última janela treinada
    # Por simplicidade, exemplo genérico:
    return {"AAPL": 0.34, "MSFT": 0.33, "GOOGL": 0.33}

# 5) iniciar loop de paper trading
# paper_trading_loop(ASSETS, weights_provider, interval_seconds=60)
