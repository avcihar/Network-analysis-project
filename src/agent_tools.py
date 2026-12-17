from __future__ import annotations

"""Gemini API Function Calling Araç Tanımları ve AI Şef Ajanı.

Sahip: Muhammad Hamza İqbal (~80-100 satır hedef)
Çapraz İnceleme: İbrahim Gündoğmuş
Girdi: src/engine.py içindeki 4 deterministik sorgu fonksiyonu, GEMINI_API_KEY
Çıktı: src/contracts.py zarf şemalarına (JSON object) dayalı halüsinasyonsuz AI Şef yanıtları
"""


def get_gemini_tool_declarations() -> list[dict]:
    """engine.py içindeki 4 deterministik sorgu fonksiyonunu Gemini API
    function calling araç tanımları olarak döndürür.
    """
    raise NotImplementedError("Muhammad Hamza İqbal tarafından Faz 3'te implemente edilecek.")


def dispatch_tool_call(tool_name: str, tool_args: dict) -> dict:
    """Gemini tarafından çağrılan araç adını ilgili engine.py fonksiyonuna yönlendirir;
    dönen TypedDict zarf yanıtını (JSON object) araç çıktısı olarak iletir.
    """
    raise NotImplementedError("Muhammad Hamza İqbal tarafından Faz 3'te implemente edilecek.")


def run_chef_agent(
    user_message: str,
    chat_history: list[dict] | None = None,
) -> str:
    """Gemini Function Calling döngüsünü çalıştırarak graf skorlarına dayalı
    AI Şef yanıtı veya sıfırdan tarif üretir.
    """
    raise NotImplementedError("Muhammad Hamza İqbal tarafından Faz 3'te implemente edilecek.")
