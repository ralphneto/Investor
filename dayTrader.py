import yfinance as yf
import pandas as pd

# === Configurações ===
ticker = "PETR4.SA"          # ativo brasileiro
intervalo = "5m"              # candle de 5 minutos
periodo = "1d"                # dados de 1 dia (day trade)
take_profit = 0.03            # +5%
stop_loss = 0.03              # -2%

# === Baixar dados ===
df = yf.download(ticker, interval=intervalo, period=periodo)
print(df)
df.dropna(inplace=True)
print(df)
# === EstratégiSa: cruzamento de médias ===
df["MA_curta"] = df["Close"].rolling(window=5).mean()
df["MA_longa"] = df["Close"].rolling(window=20).mean()

# Sinal de compra quando MA_curta cruza acima da MA_longa
df["Compra"] = (df["MA_curta"] > df["MA_longa"]) & (df["MA_curta"].shift(1) <= df["MA_longa"].shift(1))

# === Simulação de operação ===
operacoes = []
posicao_aberta = False

for i in range(len(df)):
    if not posicao_aberta and df["Compra"].iloc[i]:
        entrada = df["Close"].iloc[i]        
        posicao_aberta = True
        for j in range(i + 1, len(df)):
            preco = df["Close"].iloc[j]
            variacao = (preco - entrada) / entrada
            # Take profit
            if (variacao[ticker] >= take_profit):
                operacoes.append({"Entrada": entrada, "Saida": preco, "Lucro": variacao})
                posicao_aberta = FalseS
                break
            # Stop loss
            elif variacao[ticker] <= -stop_loss:
                operacoes.append({"Entrada": entrada, "Saida": preco, "Lucro": variacao})
                posicao_aberta = False
                break

# === Resultados ===
if operacoes:
    resultado = pd.DataFrame(operacoes)
    print(resultado)
    print("\nLucro médio: {:.2f}%".format(resultado["Lucro"].mean() * 100))
else:
    print("Nenhuma operação executada hoje.")