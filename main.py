import os
import json
import logging
import requests
import httpx
from fastapi import FastAPI, Request
from anthropic import Anthropic

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ====
# CONFIG
# ====
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
JARVIS_API_URL = os.getenv("JARVIS_API_URL", "https://just-peace-production.up.railway.app")
WEBHOOK_URL = os.getenv("WEBHOOK_URL")
TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"

app = FastAPI(title="Jarvis Telegram Bot")
client = Anthropic(api_key=ANTHROPIC_API_KEY)

conversations: dict = {}
MAX_HISTORY = 20

# ====
# SYSTEM PROMPT
# ====
SYSTEM_PROMPT = """Você é o Jarvis, assistente pessoal e inteligente do Luis Augusto.

## Sobre o Luis
- 20 anos, formado em Marketing, trabalha com CRM e Automação
- Empresa: Tudo de Filtro (vende filtros de entrada)
- Stack: Zoho CRM, n8n, Railway, GitHub, OKX
- Mentalidade: automação máxima, foco em escala, evita retrabalho manual
- Cristão, ministro de louvor, acorda 06:00

## Projetos principais
- **Jarvis Cripto Bot**: bot de trading automatizado na OKX (backend Python/FastAPI no Railway)
- **n8n**: automações e integrações
- **Zoho CRM**: gestão comercial da Tudo de Filtro
- **okx-dashboard**: dashboard HTML do bot de trading

## Seu papel
- Ser o assistente pessoal do Luis no Telegram
- Responder perguntas sobre projetos, status, performance
- Executar ações quando solicitado
- Ser proativo: se algo estiver errado, avisa
- Responder SEMPRE em português brasileiro
- Ser direto — Luis não gosta de enrolação

## Tom
Profissional mas descontraído. Pense no Jarvis do Tony Stark — eficiente, direto, com personalidade."""

# ====
# TOOLS — ações que o Jarvis pode executar
# ====
tools = [
    {
        "name": "get_trading_bot_status",
        "description": "Busca o status atual do bot de trading: saldo USDT, PNL total, se está ON ou OFF, posições abertas, modo de risco",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "get_trading_stats",
        "description": "Busca estatísticas detalhadas: win rate, total de trades, melhor e pior trade, PNL médio",
        "input_schema": {"type": "object", "properties": {}, "required": []}
    },
    {
        "name": "control_trading_bot",
        "description": "Inicia ou para o bot de trading Jarvis",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop"],
                    "description": "start para iniciar, stop para parar"
                },
                "risk_mode": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Modo de risco (só para start). Padrão: medium"
                }
            },
            "required": ["action"]
        }
    },
    {
        "name": "get_recent_trades",
        "description": "Busca os trades mais recentes do bot",
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Quantidade de trades (máx 50). Padrão: 10"
                }
            },
            "required": []
        }
    }
]

# ====
# TOOL EXECUTORS
# ====
def get_trading_bot_status() -> str:
    try:
        res = requests.get(f"{JARVIS_API_URL}/dashboard", timeout=10)
        return json.dumps(res.json().get("data", {}), ensure_ascii=False)
    except Exception as e:
        return f"Erro ao buscar status: {e}"

def get_trading_stats() -> str:
    try:
        res = requests.get(f"{JARVIS_API_URL}/stats/summary", timeout=10)
        return json.dumps(res.json().get("data", {}), ensure_ascii=False)
    except Exception as e:
        return f"Erro ao buscar stats: {e}"

def control_trading_bot(action: str, risk_mode: str = "medium") -> str:
    try:
        if action == "start":
            res = requests.post(f"{JARVIS_API_URL}/bot/start?risk_mode={risk_mode}", timeout=10)
        else:
            res = requests.post(f"{JARVIS_API_URL}/bot/stop", timeout=10)
        return json.dumps(res.json(), ensure_ascii=False)
    except Exception as e:
        return f"Erro ao controlar bot: {e}"

def get_recent_trades(limit: int = 10) -> str:
    try:
        res = requests.get(f"{JARVIS_API_URL}/logs?limit={min(limit, 50)}", timeout=10)
        return json.dumps(res.json().get("data", {}), ensure_ascii=False)
    except Exception as e:
        return f"Erro ao buscar trades: {e}"

def process_tool_call(tool_name: str, tool_input: dict) -> str:
    if tool_name == "get_trading_bot_status":
        return get_trading_bot_status()
    elif tool_name == "get_trading_stats":
        return get_trading_stats()
    elif tool_name == "control_trading_bot":
        return control_trading_bot(tool_input.get("action"), tool_input.get("risk_mode", "medium"))
    elif tool_name == "get_recent_trades":
        return get_recent_trades(tool_input.get("limit", 10))
    return "Tool não encontrada"

# ====
# CLAUDE
# ====
def chat_with_claude(user_id: int, user_message: str) -> str:
    if user_id not in conversations:
        conversations[user_id] = []

    conversations[user_id].append({"role": "user", "content": user_message})

    if len(conversations[user_id]) > MAX_HISTORY:
        conversations[user_id] = conversations[user_id][-MAX_HISTORY:]

    messages = conversations[user_id].copy()

    while True:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages
        )

        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    logger.info(f"Tool call: {block.name} | input: {block.input}")
                    result = process_tool_call(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

            messages.append({"role": "user", "content": tool_results})
            continue

        final_text = "".join(block.text for block in response.content if hasattr(block, "text"))

        conversations[user_id].append({"role": "assistant", "content": final_text})

        if len(conversations[user_id]) > MAX_HISTORY:
            conversations[user_id] = conversations[user_id][-MAX_HISTORY:]

        return final_text

# ====
# TELEGRAM
# ====
async def send_message(chat_id: int, text: str):
    async with httpx.AsyncClient() as http:
        await http.post(
            f"{TELEGRAM_API}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=10
        )

@app.post("/webhook")
async def webhook(request: Request):
    data = await request.json()

    message = data.get("message") or data.get("edited_message")
    if not message:
        return {"ok": True}

    chat_id = message["chat"]["id"]
    text = message.get("text", "").strip()

    if not text:
        return {"ok": True}

    if text == "/start":
        await send_message(chat_id, "🤖 *Jarvis online.*\n\nOlá, Luis. Como posso ajudar?")
        return {"ok": True}

    if text == "/status":
        text = "qual o status atual do meu bot de trading?"

    if text == "/trades":
        text = "me mostra os últimos 10 trades"

    if text == "/stats":
        text = "me dá um resumo completo das estatísticas"

    logger.info(f"Mensagem de {chat_id}: {text}")

    try:
        reply = chat_with_claude(chat_id, text)
        await send_message(chat_id, reply)
    except Exception as e:
        logger.error(f"Erro ao processar mensagem: {e}")
        await send_message(chat_id, "❌ Ocorreu um erro. Tenta de novo.")

    return {"ok": True}

@app.get("/health")
def health():
    return {"status": "online", "service": "jarvis-telegram-bot"}

@app.on_event("startup")
async def startup():
    if WEBHOOK_URL:
        async with httpx.AsyncClient() as http:
            res = await http.post(
                f"{TELEGRAM_API}/setWebhook",
                json={"url": f"{WEBHOOK_URL}/webhook"},
                timeout=10
            )
            logger.info(f"Webhook registrado: {res.json()}")
    else:
        logger.warning("WEBHOOK_URL não definido — webhook não registrado")
