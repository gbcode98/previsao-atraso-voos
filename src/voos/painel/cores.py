"""As cores do painel nos temas claro e escuro. As do Streamlit ficam no `config.toml` dele."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Cores:
    fundo: str  # Dos cartões, e portanto dos gráficos.
    borda: str
    texto: str
    texto_2: str
    grade: str
    eixo: str
    azul: str
    azul_claro: str
    vermelho: str
    verde: str
    laranja: str
    apagado: str  # Os aviões que não atrasam.
    baixo: str
    baixo_fundo: str
    medio: str
    medio_fundo: str
    alto: str
    alto_fundo: str


CLARO = Cores(
    fundo="#ffffff",
    borda="#dce5f0",
    texto="#14202e",
    texto_2="#5b6878",
    grade="#e6ecf3",
    eixo="#b9c5d3",
    azul="#257de0",
    azul_claro="#b6d5f8",
    vermelho="#ec4647",
    verde="#00b894",
    laranja="#f47230",
    apagado="#a9b8c9",
    baixo="#006c10",
    baixo_fundo="#e3f5e6",
    medio="#7a4b00",
    medio_fundo="#fdf0d0",
    alto="#a81f20",
    alto_fundo="#fde6e6",
)
ESCURO = Cores(
    fundo="#141d2b",
    borda="#26344a",
    texto="#eaf0f7",
    texto_2="#9fb0c6",
    grade="#26344a",
    eixo="#41526b",
    azul="#338ced",
    azul_claro="#2b5c95",
    vermelho="#eb6263",
    verde="#00a888",
    laranja="#e76624",
    apagado="#4a5a70",
    baixo="#7fd98a",
    baixo_fundo="#17351f",
    medio="#f7c65a",
    medio_fundo="#3a2d10",
    alto="#ff9c9c",
    alto_fundo="#43191d",
)


def variaveis_css(em_uso: Cores) -> str:
    """As cores como variáveis (`--azul-claro`), para o `estilo.css` valer nos dois temas.

    Quem troca de tema com a página aberta não faz o Streamlit rodar de novo. Por isso o navegador
    recebe as duas cores e escolhe; `em_uso` fica para os antigos, que não conhecem `light-dark`.
    """

    def bloco(valores: dict[str, str]) -> str:
        linhas = (f"--{nome.replace('_', '-')}: {cor};" for nome, cor in valores.items())
        return f":root {{ {' '.join(linhas)} }}"

    escuro = asdict(ESCURO)
    duas = {nome: f"light-dark({cor}, {escuro[nome]})" for nome, cor in asdict(CLARO).items()}
    return f"{bloco(asdict(em_uso))}\n@supports (color: light-dark(red, red)) {{ {bloco(duas)} }}"
