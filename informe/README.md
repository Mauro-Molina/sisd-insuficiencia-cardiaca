# Informe técnico

`TC_GrupoFTE_Molina_InsuficienciaCardiaca.pdf` es el informe entregado; `informe.tex` es su fuente.

Para regenerarlo (desde la raíz del repositorio):

```bash
PYTHONPATH=src python -m sisd.experimentos     # resultados/resultados.json y resultados/figuras/
python informe/figuras_informe.py              # gráficas adicionales en informe/fig/
cd informe && xelatex informe.tex && xelatex informe.tex
mv informe.pdf TC_GrupoFTE_Molina_InsuficienciaCardiaca.pdf
```

Requiere XeLaTeX con `polyglossia` (español) y la fuente Latin Modern.
