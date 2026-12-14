"""aiogram 3.x Finite State Machine (FSM) definitions."""

from aiogram.fsm.state import State, StatesGroup


class VerificationStates(StatesGroup):
    """FSM states for linking and verifying a user's Pocket Option Trader ID."""

    waiting_for_trader_id = State()


class AdminStates(StatesGroup):
    """FSM states for administrator operations."""

    waiting_for_broadcast_message = State()
    waiting_for_user_lookup = State()
    waiting_for_manual_vip_grant = State()
    waiting_for_news_lock = State()
