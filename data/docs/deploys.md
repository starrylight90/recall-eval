# Deployment Guide

Production deploys use a canary release. The canary receives 5 percent of traffic for 30 minutes before the rollout continues to 100 percent.

A deploy is automatically rolled back when the error rate exceeds 2 percent during the canary window. Database migrations must be backward compatible so that a rollback never needs a schema change.

Deploys are frozen on Fridays after 14:00 and during declared severity 1 incidents.
