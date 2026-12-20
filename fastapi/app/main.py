from fastapi import FastAPI, Query, HTTPException # type: ignore
import json
from pydantic import BaseModel
app=FastAPI()

class Patient(BaseModel):
  id:int 
  name:str 
  age: int 
  city: str 
  blood_group: str 
  is_active: bool

class PatientUpdate(BaseModel):
  id:int |None =None
  name:str |None =None
  age: int |None =None
  city: str |None =None
  blood_group: str |None =None
  is_active: bool |None =None

def load_data():
  with open("data.json","r",encoding="utf-8") as file:
    data=json.load(file)
  return data

@app.get("/")
def hello():
  return {"message":"Patient Management System"}

@app.get("/about")
def about():
  return {"message":"A fully functional Patient Management System"}


@app.get("/patients")
def get_all_patients():
  data=load_data()
  return {"patients":data}

@app.get("/patient/{patient_id}")
def get_patient(patient_id:int):
  data=load_data()
  patient=None
  for pt in data:
    if pt["id"]==patient_id:
      patient=pt
  if patient is None:
    return {"error":"No patient with given id found"}
  return {"data":patient}

@app.get("/find_patients")
def find_patients(city: str | None = Query(default=None), is_active: bool | None = Query(default=None)):
  data=load_data()
  patients=[]
  for pt in data:
    if pt["city"]==city and pt["is_active"]==is_active:
      patients.append(pt)
  if len(patients)==0:
    return {"error":"No patients with given filter found"}
  return {"data":patients}

@app.post("/add_patient")
def add_patient(patient:Patient):
  new_patient={
    "id":patient.id,
    "name":patient.name,
    "age":patient.age,
    "city":patient.city,
    "blood_group":patient.blood_group,
    "is_active":True
  }
  data=load_data()
  data.append(new_patient)

  with open("data.json","w",encoding="utf-8") as file:
    json.dump(obj=data,fp=file,indent=4,ensure_ascii=False)
  return {"message":"Patient added successfully"}

@app.patch("/update_patient/{patient_id}")
def update_patient(patient_id:int, patient:PatientUpdate):
  data=load_data()
  target_patient=None
  for pt in data:
    if pt["id"]==patient_id:
      target_patient=pt

  if target_patient is None:
    raise HTTPException(400,"No such patient")
  changes = patient.model_dump(exclude_unset=True)
  target_patient.update(changes)

  new_data=[]
  for pt in data:
    if pt["id"]==patient_id:
      new_data.append(target_patient)
    else:
      new_data.append(pt)

  with open("data.json","w",encoding="utf-8") as file:
    json.dump(obj=new_data,fp=file,indent=4,ensure_ascii=False)
  return {"message":"Patient updated successfully"}
  
@app.delete("/delete_patient/{patient_id}")
def delete_patient(patient_id:int):
  data=load_data()
  new_data=[]
  target_patient=None
  for pt in data:
    if pt["id"]!=patient_id:
      new_data.append(pt)
    else:
      target_patient=pt 

  if target_patient is None:
    raise HTTPException(400,"No such patient found")

  with open("data.json","w",encoding="utf-8") as file:
    json.dump(obj=new_data,fp=file,indent=4,ensure_ascii=False)
  return {"message":"Patient deleted successfully"}
