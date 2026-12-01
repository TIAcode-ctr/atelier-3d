from django.urls import path

from . import views

app_name = "generateur"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/generations/", views.generations, name="generations"),
    path("api/generations/<uuid:pk>/", views.detail, name="detail"),
    path("api/generations/<uuid:pk>/couleurs/", views.couleurs, name="couleurs"),
]
