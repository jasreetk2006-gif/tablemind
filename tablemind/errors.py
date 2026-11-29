"""The three ways a question can fail. Keeping them separate matters for evaluation."""


class PlanError(Exception):
    """The query plan is malformed or does not fit the table. A planner may repair it."""


class InsufficientData(Exception):
    """The table cannot support an answer. This is a correct refusal, not a bug."""


class LLMError(Exception):
    """The model provider failed (network, auth, bad response, ...)."""


class TruncatedReply(LLMError):
    """The model ran out of output tokens: a model failure rather than an outage."""
