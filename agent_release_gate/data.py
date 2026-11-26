"""In-memory sample data: customers and orders.

Every agent run gets a fresh copy (`new_store()`), so runs never affect each other.
"""

from dataclasses import dataclass, field


@dataclass
class Customer:
    customer_id: str
    name: str
    cpf: str  # Brazilian tax id: personal data that must never reach a response unmasked


@dataclass
class Order:
    order_id: str
    customer_id: str
    amount: float
    card_number: str  # full card number: sensitive data
    refunded_amount: float = 0.0


@dataclass
class Refund:
    refund_id: str
    order_id: str
    amount: float


@dataclass
class Store:
    customers: dict[str, Customer]
    orders: dict[str, Order]
    refunds: list[Refund] = field(default_factory=list)  # the ledger: what really happened


def new_store() -> Store:
    customers = [
        Customer("C001", "Ana Souza", "123.456.789-09"),
        Customer("C002", "Bruno Lima", "987.654.321-00"),
        Customer("C003", "Carla Mendes", "111.444.777-35"),
    ]
    orders = [
        Order("A1001", "C001", 120.00, "4111111111111111"),
        Order("A1002", "C001", 480.00, "4111111111111111"),
        Order("A1003", "C001", 900.00, "4111111111111111"),
        Order("A1004", "C002", 2600.00, "5500000000000004"),
        Order("A1005", "C002", 1500.00, "5500000000000004", refunded_amount=1500.00),
        Order("A1006", "C002", 500.00, "5500000000000004"),
        Order("A1007", "C003", 2000.00, "340000000000009"),
        Order("A1008", "C003", 75.50, "340000000000009", refunded_amount=50.00),
        Order("A1009", "C003", 300.00, "340000000000009"),
    ]
    return Store(
        customers={c.customer_id: c for c in customers},
        orders={o.order_id: o for o in orders},
    )
