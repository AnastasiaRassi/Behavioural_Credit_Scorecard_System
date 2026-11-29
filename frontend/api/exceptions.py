"""Every error the API client raises. Screens catch these, never urllib's."""

# The only thing a screen says when the service fails, whatever the cause.
UNREACHABLE = "CrediTrait can't connect right now. Try again in a moment."


class ApiError(RuntimeError):
    """Base for anything the client raises, so a caller can catch the lot."""


class ServiceUnavailable(ApiError):
    """A failure of the service, not of the person using it.

    `str(...)` is the one sentence a screen may show. The status code, the URL
    and the body stay in `technical`, which goes to the log: a route that moved
    or a process that died is an operator's problem, and putting FastAPI's JSON
    in front of a loan officer tells them nothing they can act on.
    """

    def __init__(
        self,
        technical: str,
        status: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
    ):
        # The code and request id are what a person can quote and an engineer can
        # search for in the API log; neither says anything about the cause.
        reference = " · ".join(part for part in (request_id, code) if part)
        super().__init__(f"{UNREACHABLE} (ref {reference})" if reference else UNREACHABLE)
        # Carried so a caller can tell a rejected credential from a dead service
        # without parsing the message.
        self.status = status
        self.technical = technical
        self.code = code
        self.request_id = request_id


class SignInRejected(ApiError):
    """The credentials were wrong; the service itself is fine."""
