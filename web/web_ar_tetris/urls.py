from __future__ import annotations

from django.urls import path

from web_ar_tetris.game.views import index

urlpatterns = [
    path("", index, name="index"),
]
