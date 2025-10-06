# Databricks notebook source


# COMMAND ----------

!pip install openai

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from openai import OpenAI
from getpass import getpass

# COMMAND ----------

OpenAKkey = getpass('Enter your Databricks API key: ')

# COMMAND ----------

client = OpenAI(api_key=OpenAKkey)

# COMMAND ----------

def monte_carlo_gbm(
    S0: float,           
    mu: float,           
    sigma: float,        
    T: float,            
    steps: int,          
    n_sims: int          
) -> np.ndarray:
    dt = T / steps
    price_paths = np.zeros((steps + 1, n_sims))
    price_paths[0] = S0

    for t in range(1, steps + 1):
        Z = np.random.standard_normal(n_sims)
        price_paths[t] = price_paths[t - 1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )

    return price_paths

# COMMAND ----------

def explain_with_gpt(results: dict) -> str:
    prompt = f""" You are a financial analyst. Interpret these Monte Carlo simulation results
    for a stock price projection:

    Expected Price: {results['mean']}
    Median Price: {results['median']}
    5th Percentile: {results['p5']}
    95th Percentile: {results['p95']}

    Explain in plain English what this means for an investor, be direct and offer suggestions. """

    response = client.responses.create(
        model = "gpt-4.1-mini",
        input = prompt,
    )
    return response.output_text

# COMMAND ----------

def granu_mc():
    S0 = 28.49
    mu = 0.07
    sigma = 0.2
    T = 5.0
    steps = 252
    n_sims = 800

    paths = monte_carlo_gbm(S0, mu, sigma, T, steps, n_sims)

    plt.figure(figsize=(10, 6))
    for i in range(min(50, n_sims)):
        plt.plot(paths[:, i], lw=0.8, alpha=0.6)
    plt.title("Monte Carlo simulated price paths (GBM)")
    plt.xlabel("Time step")
    plt.ylabel("Price")
    plt.grid(True)
    plt.show()

    terminal = paths[-1]
    results = {
        "mean": np.mean(terminal),
        "median": np.median(terminal),
        "p5": np.percentile(terminal, 5),
        "p95": np.percentile(terminal, 95)
    }

    print("Expected price (mean):", results["mean"])
    print("Median price:", results["median"])
    print("5th percentile:", results["p5"])
    print("95th percentile:", results["p95"])

    explanation = explain_with_gpt(results)
    print("\nGPT Interpretation:\n", explanation)

if __name__ == "__main__":
    granu_mc()

# COMMAND ----------

