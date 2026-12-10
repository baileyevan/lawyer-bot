"""The web chat (brief R4, R5, R22-R24): a FastAPI app with one static chat page.

    python -m lawyer_bot.web

The server is stateless per request and stores no conversation: the browser keeps the
chosen state and any pending Intake situation in memory and sends them with each message.
Importing this package loads no model.
"""

from lawyer_bot.web.app import create_app

__all__ = ["create_app"]
