"""Fleet simulation and independent trajectory verification."""
from unittest.mock import patch
import missions, audit
from orders import MissionTape, design_case

def demand_for(arm):
    from dispatch import FleetDemand
    return FleetDemand

def simulate(tape,seed,arm,deadline=None):
    import reference_policy
    with patch.object(missions,"ServiceDemand",demand_for(arm)), patch.object(missions.recourse,"plan",reference_policy.plan):
        row=missions.episode(tape,seed,"zero",deadline)
    row.update(arm=arm, dispatcher=arm)
    return row

def audit_row(row,tape):
    with patch.object(audit,"ServiceDemand",demand_for(row["arm"])):
        checks,bills=audit.verify_row(row,tape)
    if row["charged"] or row["collision"]:
        raise ValueError("unexpected debit or contact")
    return checks,bills
