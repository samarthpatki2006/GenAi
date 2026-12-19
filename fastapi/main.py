from fastapi import FastAPI # type: ignore

app=FastAPI()

@app.get("/")
def hello():
  return {"message":"Patient Management System"}

@app.get("/about")
def about():
  return {"message":"A fully functional Patient Management System"}