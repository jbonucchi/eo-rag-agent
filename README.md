# EO RAG + Tool-Using Agent

Minimal local RAG and tool-using agent for Earth-observation data.  
It retrieves from short scientific documents, calls analysis tools on sample flux data, and generates grounded answers with an open model. Includes provenance logging and a Colab notebook walkthrough.

## Features
- Retrieval over Earth-observation documents (AmeriFlux quality flags, surface energy budget, solar radiation)
- Provenance logging (which documents were retrieved and which tool ran)
- Tool use on real sample flux data (summary statistics and energy-balance residual)
- Grounded generation with an open model (Qwen2.5-1.5B-Instruct)
- Container-ready project layout

## Quick Start (Google Colab)
1. Upload this repository (or the project folder) to Google Drive.
2. Open the included notebook `LLM_RAG_Agent.ipynb` in Colab.
3. Run the cells in order. The notebook mounts Drive, installs requirements, and walks through the agent.

## Local Setup
```bash
pip install -r requirements.txt
python -m src.agent
```

## Project Structure

eo-rag-agent/

├── data/

│   ├── docs/              # Short EO knowledge documents

│   └── sample_flux.csv    # Sample half-hourly flux data

├── src/

│   ├── rag.py             # Embedding + Chroma retrieval

│   ├── tools.py           # Flux stats and energy-balance tools

│   └── agent.py           # Agent loop with provenance

├── Dockerfile

├── requirements.txt

└── LLM_RAG_Agent.ipynb    # Colab walkthrough

## Example Questions

“Explain the surface energy budget equation”

“Give me the flux statistics from the sample data”

“Check the energy balance using the sample dataset”

“What quality flags should I use for AmeriFlux heat flux data?”

## Notes

First run downloads the embedding model and the language model.

The agent currently uses simple keyword matching to decide when to call a tool.

Sample flux data can be regenerated from the notebook if needed.
