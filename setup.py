from setuptools import setup, find_packages

setup(
    name="agent-memory-system",
    version="1.0.0",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "langchain-core>=0.2.0",
        "langchain-openai>=0.1.0",
        "langgraph>=0.2.0",
        "zep-cloud>=1.0.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "pydantic>=2.7.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0.0",
    ],
)
