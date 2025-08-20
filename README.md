# Simulador de Lucro para Casas de Apostas com Machine Learning

Este projeto realiza uma simulação de apostas esportivas utilizando dados reais da Premier League, modelos de machine learning e cenários de odds com e sem ruído. O objetivo é mostrar o impacto da qualidade do modelo e da margem de lucro nas odds sobre o resultado financeiro da casa de apostas.

## Objetivo

Demonstrar, por meio de simulação, como casas de apostas podem perder dinheiro se não utilizarem modelos robustos para precificar odds, especialmente em cenários com ruído (erros ou distorções nas probabilidades). O programa compara o lucro da casa em dois cenários:
- Odds calculadas corretamente (probabilidades do modelo + margem de lucro)
- Odds com ruído (probabilidades distorcidas + margem de lucro)

## Como funciona

1. **Extração dos dados**: O script lê os últimos 1000 jogos da Premier League de um banco SQLite.
2. **Feature engineering**: Calcula atributos táticos dos times, forma recente e qualidade dos jogadores titulares.
3. **Modelagem**: Treina vários modelos de classificação (Logistic Regression, Random Forest, Decision Tree, SVM) e seleciona o melhor.
4. **Cálculo das odds**:
   - Odds justas: baseadas nas probabilidades do modelo (referência teórica)
   - Odds da casa: odds justas + margem de lucro (10%)
   - Odds com ruído: probabilidades do modelo + ruído gaussiano (ex: 30%) + margem de lucro
5. **Simulação de apostas**:
   - Supõe R$1.000.000 investido em 1000 jogos (R$333,33 por resultado por jogo)
   - Calcula o lucro da casa em ambos os cenários
6. **Resultados**: Exibe odds, total investido e lucros da casa para cada cenário

## Como rodar

1. Instale as dependências:
   ```bash
   pip install pandas numpy scikit-learn tqdm
   ```
2. Certifique-se de ter o arquivo `database.sqlite` na mesma pasta do script.
3. Execute o script:
   ```bash
   python explore_db.py
   ```

## Interpretação dos resultados

- **Odds justas**: Apenas para referência, não usadas na simulação.
- **Odds da casa (sem ruído)**: Odds reais oferecidas, calculadas corretamente com margem de lucro.
- **Odds da casa (com ruído)**: Odds distorcidas por ruído, simulando erros ou imprecisão do modelo.
- **Lucro da casa**: Mostra quanto a casa ganharia (ou perderia) em cada cenário, dado o total investido.

## Estrutura do projeto

- `explore_db.py`: Script principal de extração, modelagem e simulação.
- `database.sqlite`: Banco de dados com os jogos da Premier League.
- `README.md`: Este arquivo.

## Observações

- O valor do ruído pode ser ajustado no script para simular diferentes cenários.
- O cálculo do rating dos jogadores está fixo em 70 para acelerar testes; basta reverter para o cálculo real se desejar.
- O script pode ser adaptado para outras ligas ou volumes de jogos.

## Licença

MIT
