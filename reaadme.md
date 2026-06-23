🪐 Vedic Astrology Prediction System

An end-to-end, fully automated Vedic Astrology (Jyotish) prediction pipeline. This system combines the mathematical precision of the VedAstro library (powered by the Swiss Ephemeris) with the natural language synthesis capabilities of Large Language Models (LLMs) via the HuggingFace Inference API.

The entire workflow is orchestrated using LangGraph to ensure strict separation of concerns: the LLM never performs astronomical calculations, and the math engine never writes the interpretations.

✨ Features

Natural Language Parsing: Automatically extracts birth date, time, and city from conversational user input.

Precision Geocoding: Automatically resolves cities to exact Latitude/Longitude and historical UTC offsets.

Deep Astrological Calculations: - Computes the D1 (Rasi) foundation chart (Lagna, planet signs, houses, nakshatras, padas, and aspects).

Computes Divisional Charts (Vargas): D2 (Wealth), D6 (Health), D9 (Marriage), and D10 (Career).

Calculates the current active Vimshottari Dasha.

Domain-Specific AI Synthesis: Generates detailed, narrative readings for:

💰 Wealth & Financial Prosperity

🏥 Health & Vitality

❤️ Marriage & Relationships

🏢 Career & Professional Life

100% Free & Open Source Backend: Configured to use the free HuggingFace Serverless Inference API (defaulting to Mistral-7B-Instruct), requiring no paid OpenAI keys.

🏗️ Architecture / Tech Stack

Orchestration: LangGraph (State Machine Pipeline)

Astrology Engine: VedAstro (C# / Python wrapper, Lahiri Ayanamsa)

LLM Integration: LangChain & HuggingFace

Location Services: geopy (Nominatim) & timezonefinder

🚀 Installation & Setup

Prerequisites: Python 3.11 is highly recommended for full compatibility with the vedastro package.

Clone the repository:

git clone [https://github.com/YOUR_USERNAME/vedic-astrology-bot.git](https://github.com/YOUR_USERNAME/vedic-astrology-bot.git)
cd vedic-astrology-bot


Create and activate a virtual environment:

# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# Mac/Linux
python3.11 -m venv venv
source venv/bin/activate


Install the dependencies:

pip install vedastro langgraph langchain langchain-huggingface huggingface_hub geopy timezonefinder pytz


Get a HuggingFace API Token:

Go to HuggingFace Settings and generate a free API token.

Export it to your environment:

# Windows (PowerShell)
$env:HUGGINGFACEHUB_API_TOKEN="your_hf_token_here"

# Mac/Linux
export HUGGINGFACEHUB_API_TOKEN="your_hf_token_here"


💻 Usage

Run the main script:

python main.py


By default, the script processes a hardcoded test query. To test your own birth details, edit the TEST_QUERY variable at the bottom of main.py:

TEST_QUERY = (
    "I was born on November 5, 2000 at 4:04 PM "
    "in Vadodara, India. "
    "Please give me a complete Vedic astrology reading covering "
    "wealth, health, marriage, and career."
)


Outputs

Upon completion, the script generates two files in the root directory:

vedic_reading_report.txt: The final, beautifully formatted astrological report.

vedic_reading_log.txt: A step-by-step execution log of the LangGraph pipeline.

⚠️ Disclaimer

This software provides automated astrological interpretations for entertainment and educational purposes only. It should not replace professional medical, financial, or psychological advice.