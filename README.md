# MindArena - Simulador de Agentes Inteligentes com Personalidade

MindArena e um projeto em Python que simula uma negociacao multiagente na qual diferentes perfis comportamentais disputam a divisao de um valor fixo. Cada agente toma decisoes com base em personalidade, objetivo, memoria curta e contexto atualizado da rodada.

O foco do projeto e mostrar como agentes com estrategias distintas podem produzir comportamento emergente mesmo em uma arquitetura simples, modular e facil de expandir. Por padrao, o sistema roda com um mock de LLM; opcionalmente, tambem pode usar OpenAI via `OPENAI_API_KEY`.

## Conceito

Cada agente possui:

- nome
- personalidade explicita
- objetivo proprio
- memoria limitada das ultimas interacoes
- estrategia implicita representada em prompt estruturado

Durante a simulacao, os agentes negociam a divisao de `R$100` em ate `5` rodadas. Eles podem:

- propor uma divisao
- aceitar a proposta atual
- rejeitar
- contra-propor

Se nenhum acordo for fechado dentro do limite, todos perdem.

## Agentes Implementados

- `Gil`: agressivo, competitivo e orientado a maximizar ganhos pessoais.
- `Certezas`: racional, analitico e guiado por risco versus retorno.
- `Wallace`: cooperativo, diplomatico e voltado ao consenso.
- `Piero`: caotico, imprevisivel e sensivel a variacoes de contexto.

## Estrutura do Projeto

```text
MindArena/
|-- main.py
|-- agents/
|   |-- __init__.py
|   `-- agent.py
|-- simulation/
|   |-- __init__.py
|   `-- engine.py
|-- prompts/
|   `-- agent_prompt.txt
|-- utils/
|   |-- __init__.py
|   |-- llm.py
|   `-- logger.py
|-- data/
|   `-- simulation_run_01.json
|-- README.md
`-- requirements.txt
```

## Como Rodar

### 1. Instale as dependencias

```bash
pip install -r requirements.txt
```

### 2. Execute uma simulacao

```bash
python main.py
```

### 3. Execute multiplas simulacoes

```bash
python main.py --runs 5
```

## Parametros uteis

```bash
python main.py --runs 3 --rounds 6 --budget 120 --seed 7
python main.py --provider openai --model gpt-4.1-mini
```

## Integracao com Modelo

A integracao com modelo de linguagem esta isolada em `utils/llm.py` pela interface:

```python
generate_response(prompt: str) -> str
```

O motor da simulacao nao depende diretamente do provedor, apenas de uma funcao que recebe um prompt estruturado e devolve uma resposta textual.

## Exemplo de Saida

```text
========================================================================
MINDARENA | SIMULACAO 1/1
========================================================================
Agentes: Gil, Certezas, Wallace, Piero | Orcamento total: R$100 | Max rodadas: 5

--- Rodada 1 ---
[Gil | propose] Gil abriu a negociacao com proposta {Gil=R$56, Certezas=R$15, Wallace=R$14, Piero=R$15}. Mensagem: Quero uma divisao que premie quem lidera a mesa.
[Certezas | counter] Certezas rejeitou a proposta anterior e enviou contraproposta {Gil=R$23, Certezas=R$31, Wallace=R$23, Piero=R$23}. Comentario: Ajustei os numeros para melhorar a eficiencia da negociacao.
[Wallace | reject] Wallace rejeitou a proposta atual de Certezas. Comentario: Nao concordo com esse equilibrio atual. Nenhuma contraproposta valida foi enviada.
[Piero | propose] Piero abriu a negociacao com proposta {Gil=R$6, Certezas=R$32, Wallace=R$23, Piero=R$39}. Mensagem: Mudei o ritmo da mesa com uma proposta nova.

--- Rodada 4 ---
[Certezas | propose] Certezas abriu a negociacao com proposta {Gil=R$24, Certezas=R$29, Wallace=R$24, Piero=R$23}. Mensagem: Estruturei uma divisao eficiente para reduzir risco de impasse.
[Wallace | accept] Wallace aceitou a proposta atual de Certezas: {Gil=R$24, Certezas=R$29, Wallace=R$24, Piero=R$23}. Comentario: Aceito em nome de um fechamento equilibrado.
[Piero | accept] Piero aceitou a proposta atual de Certezas: {Gil=R$24, Certezas=R$29, Wallace=R$24, Piero=R$23}. Comentario: Hoje eu topo, antes que tudo desabe.

--- Rodada 5 ---
[Gil | accept] Gil aceitou a proposta atual de Certezas: {Gil=R$24, Certezas=R$29, Wallace=R$24, Piero=R$23}. Comentario: Aceito porque ainda saio na frente.

RESULTADO FINAL: Acordo fechado na rodada 5: {Gil=R$24, Certezas=R$29, Wallace=R$24, Piero=R$23} | Vencedor(es): Certezas
```

## Diferenciais do Projeto

- arquitetura modular e facil de expandir
- memoria curta por agente influenciando decisoes futuras
- prompt estruturado com estado completo da negociacao
- logs persistidos em JSON na pasta `data/`
- mock de LLM com comportamento coerente por personalidade
- suporte a execucao em lote com placar acumulado

## Possiveis Melhorias Futuras

- interface web com visualizacao das rodadas
- memoria semantica com embeddings
- novos cenarios alem de negociacao
- reputacao entre agentes ao longo de varias simulacoes
- dashboards com metricas de acordo, impasse e ganho medio

## Por que este projeto funciona bem em portfolio

MindArena demonstra conceitos relevantes para IA aplicada e sistemas multiagentes:

- modelagem de agentes autonomos
- engenharia de prompt
- simulacao com estado compartilhado
- desacoplamento entre logica de dominio e camada de LLM
- observabilidade com logs e persistencia

E um projeto enxuto o bastante para ser desenvolvido rapidamente, mas com apresentacao e arquitetura suficientes para demonstrar clareza tecnica.
