' Replaces ExePath() of ribbon_callbacks_installed.bas in the Store add-in.
'
' The Store package's folder changes with every version, but Windows keeps a
' fixed command for it here while the app is installed.
Private Function ExePath() As String
    ExePath = Environ("LOCALAPPDATA") & "\Microsoft\WindowsApps\xstars.exe"
End Function

' Excel runs this when it loads the add-in. A Store app cannot clean up when it
' is uninstalled, so the add-in takes itself out once its program is gone.
Sub Auto_Open()
    If StoreAppInstalled() Then Exit Sub
    Application.OnTime Now, "'" & ThisWorkbook.Name & "'!RemoveStoreAddin"
End Sub

Private Function StoreAppInstalled() As Boolean
    ' Dir() does not see app commands; the attributes do.
    Dim attributes As Long
    On Error GoTo missing
    attributes = GetAttr(ExePath())
    StoreAppInstalled = True
    Exit Function
missing:
    StoreAppInstalled = (Err.Number <> 53 And Err.Number <> 76)
End Function

Sub RemoveStoreAddin()
    Dim item As AddIn
    Dim path As String
    path = ThisWorkbook.FullName
    On Error Resume Next
    SetAttr path, vbNormal
    ThisWorkbook.ChangeFileAccess xlReadOnly
    Kill path
    For Each item In Application.AddIns
        If LCase(item.FullName) = LCase(path) Then item.Installed = False
    Next
End Sub
