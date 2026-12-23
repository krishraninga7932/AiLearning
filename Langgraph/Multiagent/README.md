# ✈️ AI Basic Travel Planner

A multi-agent AI travel planning application built with **LangGraph, LangChain, Groq, Tavily, and Streamlit**.

The application uses multiple specialized AI agents to research a destination, estimate the travel budget, analyze user preferences, and generate a personalized travel itinerary.

---

## 🚀 Features

- 🌍 Destination research using **Tavily Web Search**
- 💰 AI-powered travel budget estimation
- ❤️ Travel preference analysis
- 🧠 Supervisor-based agent routing
- ✍️ AI-generated day-by-day travel itinerary
- 📅 Supports customizable trip duration
- 💵 Supports user-defined budget
- 🥗 Supports travel preferences such as food, activities, and interests
- 🖥️ Interactive **Streamlit UI**
- 🔄 Multi-agent workflow using **LangGraph**
- 📊 Final itinerary displayed in Markdown tables

---

## 🏗️ Architecture

```text
                         User
                          │
                          ▼
                    Streamlit UI
                          │
                          ▼
                     Supervisor
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
       Researcher       Budget      Preference
            │             │             │
            │             │             │
            └─────────────┼─────────────┘
                          ▼
                       Writer
                          │
                          ▼
                  Final Travel Plan
