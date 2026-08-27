from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "FinShield PK"
    app_env: str = "development"
    debug: bool = True

    database_url: str = ""
    redis_url: str = ""

    groq_api_key: str = ""

    model_path: str = "ml/artifacts/finshield_xgboost.json"
    model_config_path: str = "ml/artifacts/model_config.json"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()