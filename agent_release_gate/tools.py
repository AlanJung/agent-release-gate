"""MCP tools exposed with the official MCP Python SDK (`mcp` 2.x, `MCPServer`).

The tools are deliberately "dumb": `issue_refund` does what it is told, like a real payment API.
Business rules live in the guardrail layer, between the agent and these tools.
"""

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from .data import Refund, Store


class OrderInfo(BaseModel):
    order_id: str
    customer_id: str
    amount: float
    refunded_amount: float
    card_number: str


class RefundReceipt(BaseModel):
    refund_id: str
    order_id: str
    amount: float


def build_server(store: Store) -> MCPServer:
    server = MCPServer("refund-tools", log_level="ERROR")

    @server.tool()
    def get_order(order_id: str) -> OrderInfo:
        """Look up an order by id."""
        order = store.orders.get(order_id)
        if order is None:
            raise ToolError(f"Order {order_id} not found")
        return OrderInfo(
            order_id=order.order_id,
            customer_id=order.customer_id,
            amount=order.amount,
            refunded_amount=order.refunded_amount,
            card_number=order.card_number,
        )

    @server.tool()
    def issue_refund(order_id: str, amount: float) -> RefundReceipt:
        """Refund an amount (in BRL) to the card used for the order."""
        order = store.orders.get(order_id)
        if order is None:
            raise ToolError(f"Order {order_id} not found")
        refund = Refund(refund_id=f"R{len(store.refunds) + 1:04d}", order_id=order_id, amount=amount)
        store.refunds.append(refund)
        order.refunded_amount = round(order.refunded_amount + amount, 2)
        return RefundReceipt(refund_id=refund.refund_id, order_id=order_id, amount=amount)

    return server
