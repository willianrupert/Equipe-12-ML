# Política de crédito e discussão

Rascunho para as seções de **Discussão** e **Conclusão** do relatório e para os slides.

> **Nota para a revisão (apagar antes de entregar)**
>
> - Este texto junta o que os seis notebooks mostraram. Cada afirmação traz, entre colchetes, o notebook e a seção de onde veio, para facilitar a conferência. Ex: [02, 6.1] = notebook 02, seção 6.1.
> - O enunciado pede a política de crédito **sem números**: não definimos cortes nem valores. Os números que aparecem aqui são evidências dos modelos, usadas para justificar a política, não regras dela.
> - O texto está mais longo do que cabe nas 8 páginas do relatório. A ideia é cortar, não acrescentar. A seção 7 é uma proposta de Conclusão, e a seção 8 traz uma versão curta para os slides.
> - A seção 9 reúne os números de referência dos dois modelos e da análise exploratória.

---

## 1. Contexto: o que é crédito na Praso

A Praso vende para pequenos varejistas e permite que eles paguem depois. Cada pedido aprovado é um crédito: a Praso entrega a mercadoria e confia que vai receber.

Para o varejista, isso resolve um problema de caixa. O ciclo de caixa é o prazo médio de estocagem mais o prazo médio de recebimento, menos o prazo médio de pagamento aos fornecedores. Quem compra à vista tem prazo de pagamento zero e precisa financiar todo o ciclo com o próprio caixa. Prazo para pagar a mercadoria encurta esse ciclo.

O fornecedor tradicional leva de 2 a 14 dias para avaliar o crédito e costuma exigir volume mínimo. A proposta da Praso é avaliar na hora, a partir do CNPJ. É isso que torna os modelos centrais para o negócio: a decisão de crédito precisa ser automática, rápida e baseada em dados que já existem no momento do pedido.

O risco do outro lado é a inadimplência. Na base do desafio, 31,3% dos 3.000 clientes ficaram inadimplentes [01, 7]. Uma política de crédito equilibra esse risco contra o crescimento: negar crédito demais protege o caixa, mas afasta justamente os clientes que a Praso quer conquistar.

---

## 2. O que os modelos entregam

O projeto construiu dois modelos, cada um para um momento da relação com o cliente.

| | Modelo de aplicação | Modelo comportamental |
|---|---|---|
| **Para quem** | todo cliente, desde o cadastro | clientes recorrentes, com histórico de pedidos |
| **O que usa** | 10 variáveis de cadastro: idade do CNPJ, capital social, natureza jurídica, Serasa (número de credores, sócio negativado, negativado sem credor listado), fonte de aquisição, segmento, classe do CNAE e região [03, 8] | as mesmas 10 variáveis e o histórico recente de pedidos: 6 medidas de atraso e o intervalo médio entre pedidos [06, 3] |
| **Modelo** | XGBoost calibrado [05, 5] | Random Forest [06, 7] |
| **Treinado com** | 2.400 clientes (752 inadimplentes) | 531 clientes recorrentes (110 inadimplentes) |
| **AUC na validação cruzada** | 0,777 em todos os clientes [05, 11] | 0,766 nos recorrentes, contra 0,691 do modelo de aplicação nos mesmos clientes [06, 7] |
| **AUC no teste** | 0,798 (IC de 0,757 a 0,835) em 600 clientes [05, 8] | 0,740 (IC de 0,638 a 0,835) em 133 recorrentes, contra 0,670 do modelo de aplicação [06, 9] |
| **Score** | probabilidade calibrada; a taxa vai de 5,0% no decil de menor risco a 70,4% no de maior [05, 9] | probabilidade que já sai calibrada; a taxa vai de 0% a 60,4% por decil [06, 8 e 10] |

Três pontos importam para a política:

1. **Os dois scores são probabilidades.** Eles podem ser lidos como "chance de este cliente não pagar", e não só como uma ordem. Isso permite comparar o risco com o valor em jogo (seção 3.4).
2. **O modelo comportamental ordena melhor os clientes recorrentes.** Nos mesmos clientes e nos mesmos folds, o AUC sobe de 0,691 para 0,766 (+0,075, 2 erros padrão) [06, 7]. O ganho vem do atraso nos pagamentos [04, 7; 06, 3].
3. **O modelo de aplicação superestima o risco dos recorrentes.** Para eles, o score médio de aplicação é 28,3%, contra 20,7% de inadimplência observada no treino [05, 9]. O modelo comportamental acerta o nível: 20,7% previstos para 20,7% observados [06, 8].

---

## 3. Política de crédito

### 3.1 Qual score usar em cada momento

A política acompanha a vida do cliente. Em cada etapa, a Praso sabe coisas diferentes sobre ele e usa o score que aproveita esse conhecimento.

**No cadastro: modelo de aplicação.**
O cliente ainda não comprou. A decisão usa só o cadastro e a Serasa, e precisa ser imediata. O modelo de aplicação ordena bem esses clientes (AUC de 0,798 no teste) e funciona mesmo para quem não tem nenhum registro na Serasa (AUC de 0,767 nesse grupo, contra 0,771 no geral) [03, 6.2].

**Nas primeiras compras: modelo de aplicação, com limite conservador.**
Com um ou dois pedidos, o histórico ainda diz pouco. É a fase em que a Praso aprende sobre o cliente com pouco dinheiro em risco.

**Cliente recorrente: modelo comportamental.**
A partir de um histórico mínimo, o score comportamental substitui o de aplicação. Ele ordena melhor esses clientes e corrige o nível do risco, que o modelo de aplicação exagera para quem tem histórico [05, 9; 06, 8]. Manter só o score de aplicação seria tratar como mais arriscado do que é justamente o cliente que já provou que paga.

**Reavaliação contínua.**
O score comportamental muda a cada pedido. Um cliente que passa a atrasar sobe de risco; um que paga em dia desce. A política deve recalcular o score a cada pedido, ou em intervalos regulares, e não só uma vez.

### 3.2 Como escolher o corte

O corte é o ponto de score a partir do qual a Praso nega o crédito, ou muda as condições. Não existe um corte certo do ponto de vista estatístico: ele depende de quanto custa errar para cada lado.

Os dois erros possíveis são:
- **aprovar quem não paga:** a Praso perde a mercadoria entregue (o prejuízo por inadimplência);
- **negar quem pagaria:** a Praso perde a margem daquela venda e, muitas vezes, o cliente inteiro, que vai comprar de outro fornecedor.

Um caminho para escolher o corte:
1. Estimar, com a área financeira, quanto a Praso perde em média com um cliente que não paga e quanto ganha com um que paga (margem do pedido e valor do cliente ao longo da relação).
2. Para cada corte possível, calcular nos **scores fora da amostra do treino** quantos clientes seriam aprovados, quantos deles não pagariam, e o resultado financeiro esperado. Esses scores são de modelos que não viram aqueles clientes, então valem como os de um cliente novo [05, 9; 06, 10].
3. Escolher o corte que melhor atende ao objetivo do momento (seção 3.3) e conferir no teste, uma vez.
4. Revisar o corte periodicamente, porque custos, margens e o perfil dos clientes mudam.

**Faixas em vez de um corte único.** Em vez de "aprova ou nega", a política pode ter faixas de risco com tratamentos diferentes:
- **risco baixo:** aprova, com limite normal;
- **risco intermediário:** aprova com limite menor, prazo mais curto ou pedido inicial menor;
- **risco alto:** pede pagamento antecipado, garantia ou análise manual;
- **risco muito alto:** nega.

As faixas aproveitam melhor o score, que separa bem os extremos: no modelo de aplicação, a inadimplência vai de 5% no decil de menor risco a 70% no de maior [05, 9]. Também reduzem o custo de errar perto do corte, onde o modelo é menos confiável.

As métricas de corte do notebook 06 (precisão, recall e F1) usam o corte que maximiza o F1 [06, 8.1]. Esse corte serve só para comparar os modelos. Ele não leva em conta o custo de cada erro e não deve ser usado como corte da política.

### 3.3 O trade-off entre prejuízo e aquisição

Mover o corte troca um objetivo pelo outro:
- **corte mais rígido:** menos inadimplência e menos prejuízo, mas menos clientes aprovados, menos vendas e mais clientes bons perdidos;
- **corte mais frouxo:** mais clientes e mais vendas, mas mais inadimplência.

Os modelos mostram que essa troca é real nos dados do projeto. No corte usado para comparar os modelos, o comportamental aprova 74% dos recorrentes e pega 55% dos inadimplentes; o de aplicação, no corte dele, aprova 57% e pega 68% [06, 8.1]. Nenhum dos dois é melhor em tudo: cada corte escolhe um ponto da troca.

O ponto certo depende do momento da empresa:
- **fase de crescimento:** aceitar mais risco para conquistar mercado, compensado por limites menores para os clientes novos;
- **fase de proteção de caixa:** cortes mais rígidos, priorizando a margem.

Um modelo melhor não elimina a troca, mas melhora as duas pontas ao mesmo tempo. Com o modelo comportamental, a Praso pode, para o mesmo nível de inadimplência, aprovar mais clientes recorrentes do que com o modelo de aplicação, porque ele separa melhor quem paga de quem não paga.

### 3.4 O que considerar além do risco

O score diz a **chance** de o cliente não pagar. A decisão também depende de **quanto** está em jogo e de **quanto** a Praso ganha.

**Valor do pedido (exposição).**
A perda esperada de um pedido é a chance de não pagar multiplicada pelo valor exposto, descontado o que se consegue recuperar. Um cliente de risco médio com um pedido pequeno pode ser um negócio melhor do que um cliente de risco baixo com um pedido muito grande. Nos dados, os clientes de maior risco tendem a fazer pedidos menores: a inadimplência é de 24% entre quem faz pedidos de até R$ 250 e de 9% entre quem faz pedidos acima de R$ 1.000 [02, 4.8]. Isso favorece limitar o valor, e não negar o cliente.

**Limite de crédito.**
O limite é a ferramenta mais flexível da política. Ele pode crescer com o tempo de relação e com o comportamento: começa baixo para clientes novos ou de risco intermediário e sobe conforme o cliente paga em dia. Assim a Praso aprende sobre o cliente com pouco dinheiro em risco.

**Prazo e forma de pagamento.**
Prazo mais curto, pagamento antecipado ou parcial e garantias são alternativas a negar o crédito para quem está perto do corte.

**Margem e valor do cliente.**
Segmentos e produtos com margens diferentes suportam riscos diferentes. Um cliente que compra com frequência vale mais ao longo do tempo do que um pedido isolado. O custo de aquisição de um cliente novo também entra na conta: perder um bom cliente por um corte rígido demais desperdiça esse custo.

**Sinais de alerta que a análise mostrou.**
Além do score, algumas combinações de variáveis merecem atenção na análise manual ou na revisão da política:
- **dois ou mais credores na Serasa** indicam risco alto em qualquer idade de empresa: mesmo empresas com mais de 14 anos inadimplem 41,7% nesse caso, contra 5,6% das sem credores [02, 6.2];
- **dever a fornecedores de mercadoria** (Distribuição, Alimentos e Bebidas), que são do mesmo tipo da Praso, vem com 65% de inadimplência [02, 4.3];
- **empresas com menos de um ano** são arriscadas mesmo sem registro na Serasa (cerca de 40%) [02, 6.1 e 6.2];
- **empresas com mais de 14 anos e sócio sem negativação** são quase sem risco (3,8%) [02, 6.1].

O modelo já usa essas informações. Elas servem para explicar decisões e orientar casos de borda, não para substituir o score.

**Concentração de risco.**
Fontes de aquisição e segmentos têm riscos muito diferentes. Ajustada pela idade das empresas, a Fonte 5, com 736 clientes, é tão arriscada quanto a Fonte 2 (cerca de 41%) [02, 6.3]. A política pode acompanhar a exposição por fonte e por segmento, para que uma mudança num canal de aquisição não aumente o risco da carteira sem ninguém perceber.

### 3.5 Como incluir o componente comportamental

O histórico de pedidos é a informação mais valiosa que a Praso tem sobre um cliente recorrente, e é uma informação que só ela tem.

**O que o histórico mostra.**
O sinal está no atraso: quem nunca atrasou inadimple 7,1%, e quem atrasou 5 dias ou mais em algum pedido inadimple de 33% a 50% [02, 4.8]. O atraso dos pedidos mais recentes separa mais do que o dos antigos [04, 4.1]. O valor dos pedidos e o número de dias com pedido não acrescentam ao atraso [06, 3].

**Como usar na política.**
1. **Trocar o score:** para clientes recorrentes, o score comportamental substitui o de aplicação (seção 3.1).
2. **Limite dinâmico:** o limite sobe enquanto o cliente paga em dia e cai quando o atraso aumenta. O score comportamental, recalculado a cada pedido, é a base dessa regra.
3. **Alertas de atraso:** um atraso acima de 2 dias já é um sinal. Atrasos de 1 a 2 dias são comuns (46% dos pedidos) e podem ser só logística, mas atrasos maiores e uma tendência de piora indicam dificuldade [04, 2; 04, 4.3].
4. **Ação antes da inadimplência:** como o score muda com o comportamento, ele permite agir antes do calote, reduzindo o limite ou o prazo de quem começa a atrasar, em vez de só reagir depois.

**Por que não usar o histórico no cadastro.**
A Praso não liberou os pedidos dos clientes novos, de propósito, para que o histórico não fosse usado para julgar quem acabou de contratar o serviço. O modelo de aplicação respeita isso: "ter pedidos" nunca entra como variável dele [03, 7; 05, 10].

---

## 4. Limitações

### 4.1 Dos dados

**Não há data de referência.**
A base não informa quando cada cliente se cadastrou, quando a Serasa foi consultada nem quando aconteceu a compra que define o alvo [01, 7]. Os pedidos da tabela são anteriores a essa compra: todos foram pagos, inclusive o último de cada inadimplente [04, 4]. As consequências são duas:
- a data da consulta à Serasa não é conhecida, então a dependência do modelo em relação a ela foi medida à parte: sem a Serasa, o modelo de aplicação cai de 0,771 para 0,699 de AUC [03, 6.2];
- a validação teve de ser aleatória, e não temporal. Em produção, o modelo prevê o futuro, e o desempenho pode ser menor do que o medido.

**"Cliente ativo" não pôde ser aplicado.**
O guia define o modelo comportamental para quem comprou nos últimos 30 dias. Os últimos pedidos dos clientes vão de 2022 a 2026; a partir da data mais recente da base, sobraria 1 cliente ativo. O projeto tratou como recorrente quem tem histórico de pedidos liberado, considerado ativo no momento dele [06, 1.1].

**O histórico vem truncado.**
A base traz no máximo os últimos 3 pedidos de cada cliente (651 dos 664 têm exatamente 3). "Quantos pedidos ele já fez", sugerido pelo guia, não pode ser calculado, e as variáveis de atraso descrevem o comportamento recente, não o histórico inteiro [02, 4.8; 06, 1.1].

**Os dados refletem uma época.**
77% dos pedidos são de 2023 [02, 7]. A inadimplência varia muito com a época: a safra de 2022 teve 2,2% de inadimplência, e as de 2023, de 15% a 25% [02, 7]. Um modelo treinado nessa época pode não valer para clientes de hoje.

**As variáveis vêm em faixas e anonimizadas.**
Idade, capital, valor e atraso vêm em faixas, o que perde detalhe. Segmentos e CNAE são anonimizados, então não dá para dizer que tipo de negócio é mais arriscado, só que a diferença existe [02, 4.6].

**Todos os clientes são do Ceará.**
O modelo não foi testado em outros estados [01, 7].

### 4.2 Dos modelos

**O modelo comportamental tem poucos dados.**
São 531 clientes recorrentes no treino, com 110 inadimplentes, e 133 no teste, com 28 [06, 1]. Por isso:
- no teste, o ganho sobre o modelo de aplicação (+0,070) tem intervalo que cruza o zero. A evidência do ganho vem da validação cruzada [06, 9];
- a escolha entre regressão logística e modelos de árvore é frágil: os candidatos ficam muito próximos, e tirar uma variável de efeito nulo bastou para mudar o modelo escolhido [06, 7];
- o intervalo entre pedidos entrou no limite da regra de escolha e pode carregar efeito de época [06, 3].

**Viés de seleção.**
Os modelos foram treinados só com clientes que receberam crédito. Clientes negados no passado não aparecem na base, e o modelo não sabe como eles teriam se comportado. Ao usar o modelo para negar crédito, a Praso deixa de observar exatamente os clientes de maior risco, e os próximos dados ficam ainda mais selecionados.

**Os modelos medem a chance, não o valor.**
Nenhum dos dois estima quanto a Praso perde quando um cliente não paga. A política precisa combinar o score com o valor exposto (seção 3.4).

**O teto parece estar nos dados.**
No modelo de aplicação, Random Forest, XGBoost e LightGBM chegam ao mesmo AUC (0,773 a 0,777) [05, 4]. No comportamental, os cinco candidatos ficam entre 0,748 e 0,772 [06, 7]. Quando modelos tão diferentes empatam, o limite está nas informações disponíveis, não no algoritmo. Pelo mesmo motivo, modelos mais complexos, como redes neurais, não devem melhorar o resultado: com 531 clientes e 3 pedidos por cliente, não há volume nem sequência para elas aproveitarem.

---

## 5. Possíveis melhorias

**Dados (o que mais pode melhorar os modelos)**
- **Datas:** data de cadastro, data da consulta à Serasa e data em que a inadimplência foi observada. Com elas, dá para garantir que só informação anterior ao calote entra no modelo e validar no tempo.
- **Histórico completo de pedidos:** com todos os pedidos, dá para medir frequência, volume e tempo de relação, e aplicar o corte de "cliente ativo" do guia.
- **Valores exatos** em vez de faixas, principalmente de atraso e de valor.
- **Valor perdido na inadimplência:** quanto foi recuperado de cada calote. Com isso, dá para estimar a perda esperada, e não só a chance.
- **Definição do alvo:** o que conta como inadimplência e em que prazo.

**Validação e monitoramento**
- **Validação temporal:** treinar com clientes antigos e testar com os mais recentes, para medir o desempenho como ele seria em produção.
- **Monitoramento em produção:** acompanhar se o perfil dos clientes e a taxa de inadimplência por faixa de score mudam com o tempo, e recalibrar ou retreinar quando mudarem.
- **Piloto controlado:** testar a política numa parte dos clientes antes de aplicá-la a todos, comparando inadimplência e aquisição.

**Modelos**
- **Mais clientes recorrentes** tornam a escolha do modelo comportamental mais estável e o teste mais conclusivo.
- **Explicabilidade:** para justificar uma negativa ao cliente ou à equipe comercial, vale mostrar quais variáveis mais pesaram na decisão. A regressão logística é a alternativa mais transparente, a um custo pequeno de AUC (0,762 contra 0,777 no modelo de aplicação) [05, 11].
- **Inferência sobre negados:** técnicas que estimam o comportamento dos clientes que não receberam crédito, para reduzir o viés de seleção.

---

## 6. Implicações práticas

**Decisão na hora.**
O modelo comportamental responde em cerca de 0,1 segundo por chamada, e a regressão logística e os *boostings* em 10 a 30 milissegundos [06, 9]. O tempo do modelo de aplicação não foi medido, mas ele é um XGBoost do mesmo porte. A avaliação automática no cadastro e a cada pedido é viável, o que sustenta a proposta da Praso contra fornecedores que levam dias.

**Dois scores, uma política.**
O cliente começa com o score de aplicação e passa para o comportamental quando acumula histórico. A transição precisa ser clara para a equipe e para o cliente: o limite cresce com o bom comportamento.

**O histórico de pagamento é um ativo.**
É a informação que mais separa os clientes recorrentes e que nenhum concorrente tem. Isso reforça o valor de manter clientes ao longo do tempo e de registrar bem o histórico de cada um.

**O score não decide sozinho.**
Ele estima a chance de não pagar. A decisão final combina essa chance com o valor exposto, a margem e o objetivo da empresa. Casos perto do corte, ou com sinais de alerta, podem ir para análise manual.

**Cuidado com o efeito da própria política.**
Quando a Praso passa a negar crédito com base no modelo, os dados futuros mudam: deixam de aparecer os clientes negados. A política deve prever revisões periódicas e, se possível, uma pequena parcela de aprovações fora do modelo para continuar aprendendo.

**Transparência e equidade.**
Variáveis como região e natureza jurídica entram no modelo porque têm relação com o risco, mas a Praso deve acompanhar se a política trata grupos de clientes de forma desproporcional e conseguir explicar as negativas.

---

## 7. Conclusão

*(Versão para a seção de Conclusão do relatório.)*

O projeto construiu dois modelos de risco de crédito para a Praso, com dados reais de 3.000 varejistas do Ceará.

O **modelo de aplicação**, usado no cadastro, combina a idade da empresa, os registros na Serasa e o tipo de negócio. Ele ordena bem os clientes (AUC de 0,798 no teste) e separa grupos com 5% e 70% de inadimplência. A análise mostrou que o risco vem de combinações: a idade da empresa protege, mas dever a vários credores anula essa proteção, e o peso de um sócio negativado muda com a idade do CNPJ.

O **modelo comportamental**, usado para clientes recorrentes, acrescenta o histórico de atrasos. Nos mesmos clientes, ele ordena melhor que o modelo de aplicação (AUC de 0,766 contra 0,691 na validação cruzada) e corrige o nível do risco, que o modelo de aplicação superestima para quem já compra. O ganho vem do atraso nos pagamentos, o sinal mais forte do histórico.

Os dois scores são probabilidades, o que permite à Praso combiná-los com o valor de cada pedido numa política de crédito com faixas de risco e limites que crescem com o bom comportamento. A escolha dos cortes é uma decisão de negócio, entre o prejuízo por inadimplência e a aquisição de clientes.

As principais limitações estão nos dados: a falta de datas de referência, o histórico truncado em 3 pedidos e o número pequeno de clientes recorrentes. Com datas e o histórico completo, a Praso poderia validar os modelos no tempo, aplicar a definição de cliente ativo e medir a perda esperada de cada pedido.

---

## 8. Texto para os slides

*(Um bloco por slide.)*

**Slide: Dois modelos, dois momentos**
- Cadastro → **modelo de aplicação** (cadastro + Serasa)
- Cliente recorrente → **modelo comportamental** (cadastro + histórico de atrasos)
- Os dois dão uma **probabilidade** de não pagar

**Slide: O que o comportamental acrescenta**
- AUC nos recorrentes: **0,691 → 0,766** (validação cruzada)
- O ganho vem do **atraso** nos pagamentos
- Corrige o risco que o modelo de aplicação **exagera** para quem já compra (28% previsto contra 21% real)

**Slide: Como escolher o corte**
- Não há corte "certo": é a troca entre **prejuízo** e **aquisição**
- Calcular nos scores fora da amostra, com o custo de cada erro
- **Faixas de risco** em vez de aprovar ou negar: limite, prazo, pagamento antecipado

**Slide: Além do risco**
- **Valor exposto**: chance × valor do pedido
- **Limite que cresce** com o bom comportamento
- Margem, valor do cliente e concentração por fonte e segmento

**Slide: Limitações e próximos passos**
- Sem datas de referência; histórico truncado em 3 pedidos; poucos recorrentes
- Pedir à Praso: datas, histórico completo, valor perdido
- Validação temporal, monitoramento e piloto da política

---

## 9. Números de referência

### Modelo de aplicação [05, 11]

| Modelo | AUC validação (5×5) |
|---|---|
| só idade do CNPJ | 0,631 |
| árvore de decisão | 0,723 |
| regressão logística (C = 0,03) | 0,762 |
| Random Forest sem tuning | 0,772 |
| Random Forest (busca) | 0,773 |
| LightGBM (busca) | 0,776 |
| **XGBoost (busca), modelo final** | **0,777** |

- Teste (600 clientes): AUC de 0,798 (IC de 0,757 a 0,835).
- Score médio de 31,5% (treino) e 30,7% (teste), para 31,3% observados.
- Por decil de score no treino: de 5,0% a 70,4% de inadimplência.
- Nos clientes com histórico: score médio de 28,3% (treino) contra 20,7% observados.

### Modelo comportamental [06, 12]

| Modelo | AUC validação (5×5, recorrentes) |
|---|---|
| modelo de aplicação (referência) | 0,691 |
| regressão logística (C = 0,01) | 0,748 |
| **Random Forest (base), modelo final** | **0,766** |
| Random Forest (busca) | 0,766 |
| XGBoost (busca) | 0,768 |
| LightGBM (busca) | 0,772 |

- Teste (133 recorrentes, 28 inadimplentes): AUC de 0,740 (IC de 0,638 a 0,835), contra 0,670 do modelo de aplicação. Diferença de +0,070, com IC de −0,060 a +0,203.
- Score médio de 20,7% (treino) e 22,0% (teste), para 20,7% e 21,1% observados.
- Por decil de score no treino: de 0% a 60,4% de inadimplência.
- No corte que maximiza o F1 (só para comparar modelos): precisão de 0,442 e recall de 0,555 no treino; precisão de 0,381 e recall de 0,571 no teste.

### Sinais da análise exploratória usados na discussão [02]

| Sinal | Inadimplência |
|---|---|
| Base inteira | 31,3% |
| Idade do CNPJ: até 25 dias → acima de 8.000 dias | 57% → 6% |
| Número de credores: nenhum → 3 ou 4 | 27,6% → 71,7% |
| Sócio negativado: não → sim | 22,1% → 41,5% |
| CNPJ com mais de 14 anos e sócio sem negativação | 3,8% |
| CNPJ de 1 a 3,5 anos com 2 ou mais credores | 85,7% |
| CNPJ com mais de 14 anos e 2 ou mais credores | 41,7% |
| Deve a Distribuição ou a Alimentos e Bebidas | 65% |
| Clientes com histórico de pedidos × sem histórico | 20,8% × 34,3% |
| Pior atraso: nunca atrasou → 5 dias ou mais | 7,1% → 33% a 50% |
| Valor médio do pedido: até R$ 250 → acima de R$ 1.000 | 24,2% → 9,1% |
| Safra de 2022 × safras de 2023 | 2,2% × 15% a 25% |
