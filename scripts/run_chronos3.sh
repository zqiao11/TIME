#!/bin/bash
# Chronos-3 experiments for all datasets (MODEL_SIZE: tiny, mini, small, base or large)
# Generated from datasets.yaml

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_NAME="${ENV_NAME:-chronos3}"
MODEL_SIZE="${MODEL_SIZE:-large}"
# less fragmentation on 24 GB GPUs for the long-context datasets (large)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] INFO: $1"
}

setup_conda_env() {
    source "$(conda info --base)/etc/profile.d/conda.sh"

    if conda env list | awk '{print $1}' | grep -x "$ENV_NAME" >/dev/null 2>&1; then
        log_info "Activating existing env: $ENV_NAME"
        conda activate "$ENV_NAME"
    else
        log_info "Creating new env: $ENV_NAME"
        conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
        conda activate "$ENV_NAME"

        log_info "Installing dependencies..."
        pip install "chronos-forecasting>=3.0" torch datasets gluonts dotenv
    fi
}

setup_conda_env

########################### Nature ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Water_Quality_Darwin/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "current_velocity/5T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "current_velocity/10T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "current_velocity/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "current_velocity/20T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "current_velocity/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "CPHL/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "CPHL/30T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "CPHL/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Coastal_T_S/5T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Coastal_T_S/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Coastal_T_S/20T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Coastal_T_S/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "SG_Weather/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "SG_PM25/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "NE_China_Wind/H"

########################### Energy ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Australia_Solar/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "epf_electricity_price/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "OpenElectricity_NEM/5T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "EWELD_Load/15T"

########################### Transportation ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "SG_Carpark/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Finland_Traffic/15T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Port_Activity/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Port_Activity/W"

########################### Healthcare ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "ECDC_COVID/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "ECDC_COVID/W"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Global_Influenza/W"

########################### Finance ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Crypto/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "US_Term_Structure/B"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Oil_Price/B"

########################### Economics ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Job_Claims/W"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Uncertainty_1M/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Housing_Inventory/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "JOLTS/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "US_Labor/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Vehicle_Supply/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Auto_Production_SF/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Commodity_Production/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Commodity_Import/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "WUI_Global/Q"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Global_Price/Q"

########################### Sales ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Vehicle_Sales/M"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Online_Retail_2_UCI/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Supply_Chain_Customer/D"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Supply_Chain_Location/D"

########################### CloudOPS ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "azure2019_D/5T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "azure2019_I/5T"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "azure2019_U/5T"

########################### Industry ###########################
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "Smart_Manufacturing/H"
python experiments/chronos3.py --model-size "$MODEL_SIZE" --dataset "MetroPT-3/5T"
