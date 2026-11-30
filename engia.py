import asyncio
import os
from contextlib import asynccontextmanager
from typing import List, Optional
from crewai import Agent, Crew, LLM, Task
from crewai.tools import tool
from crewai_tools import ScrapeWebsiteTool
from duckduckgo_search import DDGS
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

#TIMEOUT_SERVIDOR_SEGUNDOS = 85.0  # Ligeiramente menor que os 90s do Fetch no front-end
TIMEOUT_SERVIDOR_SEGUNDOS = 180.0  # Ligeiramente menor que os 180s do Fetch no front-end


class ItemOrcamento(BaseModel):
    nome_equipamento: str = Field(..., description="Nome e modelo do equipamento elétrico")
    tensao_nominal: str = Field(..., description="Tensão nominal (ex: 15 kV, 380/220 V)")
    potencia_ou_corrente: str = Field(..., description="Potência ou corrente nominal (ex: 300 kVA, 630 A)")
    especificacoes_tecnicas: List[str] = Field(
        default_factory=list,
        description="Lista com os principais parâmetros técnicos em tópicos curtos",
    )
    preco_minimo: Optional[float] = Field(None, description="Menor preço encontrado ou estimado")
    preco_medio: Optional[float] = Field(None, description="Preço médio estimado para orçamento")
    preco_maximo: Optional[float] = Field(None, description="Maior preço encontrado ou estimado")
    moeda: str = Field("BRL", description="Código da moeda (ex: BRL, USD)")
    fonte_ou_url: Optional[str] = Field(None, description="URL ou referência da pesquisa")


class RelatorioOrcamento(BaseModel):
    resumo_tecnico: str = Field(..., description="Parecer técnico breve sobre os itens pesquisados")
    itens: List[ItemOrcamento] = Field(..., description="Lista de equipamentos orçados")
    total_estimado: Optional[float] = Field(None, description="Soma dos preços médios dos itens")
    observacoes_gerais: List[str] = Field(
        default_factory=list,
        description="Alertas sobre impostos, prazo, frete ou necessidade de cotação formal",
    )


class RequisicaoPesquisar(BaseModel):
    parametros: str = Field(
        ...,
        min_length=3,
        description="Especificações do equipamento elétrico (tensão, potência, tipo, norma, etc.)",
        examples=["Transformador a seco 15 kV / 380-220V, 300 kVA, trifásico"],
    )


class RespostaPesquisar(BaseModel):
    status: str
    parametros_recebidos: str
    orcamento: RelatorioOrcamento


@tool("Buscar na Web")
def buscar_precos_web(consulta: str) -> str:
    """Pesquisa na internet por preços, fornecedores e especificações de equipamentos elétricos."""
    resultados = []
    try:
        with DDGS() as ddgs:
            itens_busca = ddgs.text(consulta, max_results=6) or []
            for r in itens_busca:
                resultados.append(
                    f"Título: {r.get('title')}\nURL: {r.get('href')}\nResumo: {r.get('body')}\n---"
                )
    except Exception as exc:
        return f"Falha temporária na busca web: {exc}"

    return "\n".join(resultados) if resultados else "Nenhum resultado encontrado na busca."


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "A variável de ambiente GEMINI_API_KEY não está definida. "
            "Configure com: export GEMINI_API_KEY='sua_chave'"
        )
    yield


app = FastAPI(
    title="API de Pesquisa e Orçamento com IA",
    description="Endpoint para pesquisa e orçamento de equipamentos elétricos (Web e Jetpack Compose).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

#nosso_llm = LLM(model="gemini/gemini-3.8-flash", temperature=0.1)
#nosso_llm = LLM(model="gemini/gemini-3.8-flash", temperature=0.1)
# Inicialização do client com a nova SDK (busca automaticamente GEMINI_API_KEY no ambiente) - Para rodar no Render.
client = genai.Client()
GOOGLE_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GOOGLE_API_KEY)
ferramenta_scrape = ScrapeWebsiteTool()


def _executar_crew_orcamento(parametros_limpos: str) -> RelatorioOrcamento:
    pesquisador = Agent(
        role="Engenheiro Eletricista Sênior e Auditor de Orçamentos",
        goal=(
            "Pesquisar na internet preços e especificações de equipamentos elétricos "
            "de extra, alta, média e baixa tensão com base nos parâmetros fornecidos."
        ),
        backstory=(
            "Engenheiro eletricista especialista em suprimentos e orçamentação de "
            "equipamentos elétricos industriais e de potência."
        ),
        tools=[buscar_precos_web, ferramenta_scrape],
        max_iter=3,
        verbose=True,
        llm=nosso_llm,
    )

    tarefa_pesquisa = Task(
        description=(
            f"Pesquise preços e especificações para: '{parametros_limpos}'.\n"
            "Preencha todos os campos do modelo estruturado em português. "
            "Use valores numéricos puros nos campos de preço (sem 'R$' ou texto) "
            "e coloque null quando não houver preço confiável."
        ),
        expected_output="Objeto estruturado RelatorioOrcamento em português com itens, preços numéricos e parâmetros.",
        agent=pesquisador,
        output_pydantic=RelatorioOrcamento,
    )

    equipe = Crew(
        agents=[pesquisador],
        tasks=[tarefa_pesquisa],
        verbose=True,
    )

    resultado_bruto = equipe.kickoff(inputs={"parametros": parametros_limpos})

    if resultado_bruto.pydantic is None:
        raise HTTPException(
            status_code=502,
            detail=f"O agente não retornou o JSON no formato esperado. Saída bruta: {resultado_bruto.raw}",
        )

    return resultado_bruto.pydantic


@app.post("/pesquisar", response_model=RespostaPesquisar)
async def pesquisar_internet(dados: RequisicaoPesquisar):
    parametros_limpos = dados.parametros.strip()
    if len(parametros_limpos) < 3:
        raise HTTPException(status_code=422, detail="Informe ao menos 3 caracteres nos parâmetros.")

    try:
        orcamento = await asyncio.wait_for(
            run_in_threadpool(_executar_crew_orcamento, parametros_limpos),
            timeout=TIMEOUT_SERVIDOR_SEGUNDOS,
        )
        return RespostaPesquisar(
            status="sucesso",
            parametros_recebidos=parametros_limpos,
            orcamento=orcamento,
        )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Tempo limite de {int(TIMEOUT_SERVIDOR_SEGUNDOS)}s excedido durante a pesquisa na web.",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro interno no servidor de IA: {str(exc)}")


@app.get("/", include_in_schema=False)
def raiz():
    return RedirectResponse(url="/orcamento")


@app.get("/orcamento", response_class=HTMLResponse, include_in_schema=False)
def pagina_orcamento(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="orcamento.html",
        context={"parametros": ""},
    )


@app.get("/health")
def health_check():
    return {"status": "online", "servico": "engia"}